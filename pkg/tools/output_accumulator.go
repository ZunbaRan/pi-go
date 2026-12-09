package tools

import (
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"
	"unicode/utf8"
)

const (
	// BashUpdateThrottle bounds streaming UI/RPC tool_execution_update callbacks (matching upstream BASH_UPDATE_THROTTLE_MS = 100ms).
	BashUpdateThrottle = 100 * time.Millisecond

	// MaxTempSpillBytes caps disk spill size per command (64 MiB) so runaway output floods (e.g. `yes`) cannot exhaust disk space.
	MaxTempSpillBytes = 64 * 1024 * 1024
)

// OutputSnapshot represents a point-in-time bounded tail snapshot of streaming command output.
type OutputSnapshot struct {
	Content        string
	Truncation     TruncationResult
	FullOutputPath string
	LastLineBytes  int
}

// OutputAccumulator incrementally tracks streaming stdout/stderr with strictly bounded O(1) memory,
// mirroring upstream @earendil-works/pi-coding-agent OutputAccumulator:
//   - Keeps at most `2 * maxBytes` (default 100 KB) rolling tail in memory for live snapshots.
//   - Automatically spills full output to a temp file once output exceeds `maxLines` or `maxBytes`
//     (capped on disk at MaxTempSpillBytes).
type OutputAccumulator struct {
	mu              sync.Mutex
	maxLines        int
	maxBytes        int
	maxRollingBytes int
	tempPrefix      string

	smallBuf []byte // Held only while totalBytes <= maxBytes && totalLines <= maxLines
	tailBuf  []byte // Bounded rolling window (<= maxRollingBytes)

	totalBytes             int
	newlineCount           int
	endsWithNewline        bool
	currentLineBytes       int
	lastCompletedLineBytes int

	tempFilePath string
	tempFile     *os.File
	spilledBytes int64
	finished     bool
}

// NewOutputAccumulator creates a bounded streaming output accumulator.
func NewOutputAccumulator(tempPrefix string, maxLines, maxBytes int) *OutputAccumulator {
	if maxLines <= 0 {
		maxLines = DefaultMaxLines
	}
	if maxBytes <= 0 {
		maxBytes = DefaultMaxBytes
	}
	if tempPrefix == "" {
		tempPrefix = "pi-output"
	}
	return &OutputAccumulator{
		maxLines:        maxLines,
		maxBytes:        maxBytes,
		maxRollingBytes: max(maxBytes*2, 4096),
		tempPrefix:      tempPrefix,
	}
}

// Write appends raw output bytes to the rolling tail and (when truncated) temp file.
func (a *OutputAccumulator) Write(p []byte) (int, error) {
	if len(p) == 0 {
		return 0, nil
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.finished {
		return len(p), nil
	}

	a.totalBytes += len(p)
	for _, b := range p {
		if b == '\n' {
			a.newlineCount++
			a.lastCompletedLineBytes = a.currentLineBytes
			a.currentLineBytes = 0
		} else {
			a.currentLineBytes++
		}
	}
	a.endsWithNewline = p[len(p)-1] == '\n'

	// Update bounded rolling tail buffer in O(len(p)) without growing past maxRollingBytes.
	if len(p) >= a.maxRollingBytes {
		if cap(a.tailBuf) < a.maxRollingBytes {
			a.tailBuf = make([]byte, a.maxRollingBytes)
		} else {
			a.tailBuf = a.tailBuf[:a.maxRollingBytes]
		}
		copy(a.tailBuf, p[len(p)-a.maxRollingBytes:])
	} else if len(a.tailBuf)+len(p) <= a.maxRollingBytes {
		a.tailBuf = append(a.tailBuf, p...)
	} else {
		keep := a.maxRollingBytes - len(p)
		copy(a.tailBuf, a.tailBuf[len(a.tailBuf)-keep:])
		a.tailBuf = a.tailBuf[:keep]
		a.tailBuf = append(a.tailBuf, p...)
	}

	// Spill to temp file once line or byte limit is exceeded.
	if a.tempFile != nil || a.isTruncatedLocked() {
		a.ensureTempFileLocked()
		a.writeTempLocked(p)
	} else {
		a.smallBuf = append(a.smallBuf, p...)
	}

	return len(p), nil
}

func (a *OutputAccumulator) totalLinesLocked() int {
	if a.totalBytes == 0 {
		return 0
	}
	if a.endsWithNewline {
		return a.newlineCount
	}
	return a.newlineCount + 1
}

func (a *OutputAccumulator) lastLineBytesLocked() int {
	if a.totalBytes == 0 {
		return 0
	}
	if a.endsWithNewline {
		return a.lastCompletedLineBytes
	}
	return a.currentLineBytes
}

func (a *OutputAccumulator) isTruncatedLocked() bool {
	return a.totalLinesLocked() > a.maxLines || a.totalBytes > a.maxBytes
}

func (a *OutputAccumulator) ensureTempFileLocked() {
	if a.tempFile != nil || a.tempFilePath != "" {
		return
	}
	var rnd [6]byte
	_, _ = rand.Read(rnd[:])
	dir := filepath.Join(os.TempDir(), "pi-go-output")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return
	}
	path := filepath.Join(dir, fmt.Sprintf("%s-%s.txt", a.tempPrefix, hex.EncodeToString(rnd[:])))
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return
	}
	a.tempFilePath = path
	a.tempFile = f
	if len(a.smallBuf) > 0 {
		a.writeTempLocked(a.smallBuf)
		a.smallBuf = nil
	}
}

func (a *OutputAccumulator) writeTempLocked(p []byte) {
	if a.tempFile == nil || len(p) == 0 || a.spilledBytes >= MaxTempSpillBytes {
		return
	}
	rem := MaxTempSpillBytes - a.spilledBytes
	if int64(len(p)) > rem {
		p = p[:rem]
	}
	n, _ := a.tempFile.Write(p)
	a.spilledBytes += int64(n)
}

func validUTF8TailString(b []byte) string {
	start := 0
	// Advance past at most 3 orphaned UTF-8 continuation bytes at the cut boundary.
	for start < len(b) && start < 4 && (b[start]&0xc0) == 0x80 {
		start++
	}
	return string(b[start:])
}

// Snapshot computes a tail-truncated view in O(maxBytes) without copying the full stream.
func (a *OutputAccumulator) Snapshot(persistIfTruncated bool) OutputSnapshot {
	a.mu.Lock()
	defer a.mu.Unlock()

	truncated := a.isTruncatedLocked()
	if persistIfTruncated && truncated {
		a.ensureTempFileLocked()
	}

	var tailStr string
	if !truncated && a.smallBuf != nil {
		tailStr = string(a.smallBuf)
	} else {
		tailStr = validUTF8TailString(a.tailBuf)
	}

	tr := TruncateTail(tailStr, a.maxLines, a.maxBytes)
	totalLines := a.totalLinesLocked()
	if truncated {
		tr.Truncated = true
		if tr.TruncatedBy == "" {
			if a.totalBytes > a.maxBytes {
				tr.TruncatedBy = "bytes"
			} else {
				tr.TruncatedBy = "lines"
			}
		}
	}
	tr.TotalLines = totalLines
	tr.TotalBytes = a.totalBytes
	tr.MaxLines = a.maxLines
	tr.MaxBytes = a.maxBytes

	return OutputSnapshot{
		Content:        tr.Content,
		Truncation:     tr,
		FullOutputPath: a.tempFilePath,
		LastLineBytes:  a.lastLineBytesLocked(),
	}
}

// Finish flushes and closes any open temp spill file and returns the final OutputSnapshot.
func (a *OutputAccumulator) Finish() OutputSnapshot {
	a.mu.Lock()
	if !a.finished {
		a.finished = true
		if a.isTruncatedLocked() {
			a.ensureTempFileLocked()
		}
		if a.tempFile != nil {
			_ = a.tempFile.Close()
			a.tempFile = nil
		}
	}
	a.mu.Unlock()
	return a.Snapshot(false)
}

// ReadFullOutput returns up to maxBytes of output for programmatic callers (StructuredContent).
// When the spilled temp file exceeds maxBytes, it reads only the first maxBytes/2 and last maxBytes/2
// bytes via ReadAt (matching upstream output-accumulator.js without loading huge temp files into RAM).
func (a *OutputAccumulator) ReadFullOutput(maxBytes int) (string, bool) {
	a.mu.Lock()
	path := a.tempFilePath
	small := append([]byte(nil), a.smallBuf...)
	tail := append([]byte(nil), a.tailBuf...)
	total := a.totalBytes
	a.mu.Unlock()

	if maxBytes <= 0 {
		maxBytes = structuredOutputMaxBytes
	}
	if path == "" {
		if len(small) > 0 || total == 0 {
			if len(small) <= maxBytes {
				return string(small), false
			}
			return trimUTF8Head(small[:maxBytes]), true
		}
		return validUTF8TailString(tail), total > len(tail)
	}

	f, err := os.Open(path)
	if err != nil {
		return validUTF8TailString(tail), true
	}
	defer f.Close()

	st, err := f.Stat()
	if err != nil {
		return validUTF8TailString(tail), true
	}
	size := st.Size()
	if size <= int64(maxBytes) {
		buf := make([]byte, size)
		n, _ := f.Read(buf)
		return string(buf[:n]), int64(total) > size
	}

	headLen := maxBytes / 2
	tailLen := maxBytes - headLen
	head := make([]byte, headLen)
	tailChunk := make([]byte, tailLen)
	hn, _ := f.ReadAt(head, 0)
	tn, _ := f.ReadAt(tailChunk, size-int64(tailLen))
	omitted := int64(total) - int64(hn+tn)
	if omitted < 0 {
		omitted = size - int64(hn+tn)
	}
	marker := fmt.Sprintf("\n\n... [%s omitted, see full_output_path] ...\n\n", FormatSize(int(omitted)))
	return trimUTF8Head(head[:hn]) + marker + validUTF8TailString(tailChunk[:tn]), true
}

func trimUTF8Head(b []byte) string {
	end := len(b)
	// Trim trailing incomplete multi-byte UTF-8 sequence if cut mid-rune.
	for i := 1; i <= 3 && end-i >= 0; i++ {
		c := b[end-i]
		if (c & 0x80) == 0 {
			break
		}
		if (c & 0xc0) == 0xc0 {
			if !utf8.FullRune(b[end-i : end]) {
				end -= i
			}
			break
		}
	}
	return string(b[:end])
}
