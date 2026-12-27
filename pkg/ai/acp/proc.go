// Process-tree snapshot and teardown for the `agy acp` child.
//
// Adapted from Alma (server-go/internal/acpsession/processes.go).
// Copyright (c) 2025-2026 yetone. Licensed under the MIT License.
//
// An ACP agent is a process tree (agy -> language server -> shells -> ...).
// The tree is read BEFORE anything is signalled: once the direct child is
// terminated its children are re-parented to init and can no longer be found
// by walking parent links.

package acp

import (
	"regexp"
	"strconv"
	"strings"
)

// ProcessInfo is one row of the OS process table (Pgid is 0 where unknown).
type ProcessInfo struct {
	Pid  int
	Ppid int
	Pgid int
	Comm string
}

var (
	psDetailedRE = regexp.MustCompile(`^(\d+)\s+(\d+)\s+(\d+)\s+(.+)$`)
	psPairRE     = regexp.MustCompile(`^(\d+)\s+(\d+)(?:\s+(\d+))?$`)
)

// ParsePsDetailed parses `ps -A -o pid=,ppid=,pgid=,comm=` output.
// Rows without a command column (`pid ppid [pgid]`) are accepted too.
func ParsePsDetailed(out string) []ProcessInfo {
	var rows []ProcessInfo
	for _, line := range strings.Split(out, "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		if m := psDetailedRE.FindStringSubmatch(line); m != nil {
			pid, _ := strconv.Atoi(m[1])
			ppid, _ := strconv.Atoi(m[2])
			pgid, _ := strconv.Atoi(m[3])
			rows = append(rows, ProcessInfo{Pid: pid, Ppid: ppid, Pgid: pgid, Comm: strings.TrimSpace(m[4])})
			continue
		}
		if m := psPairRE.FindStringSubmatch(line); m != nil {
			pid, _ := strconv.Atoi(m[1])
			ppid, _ := strconv.Atoi(m[2])
			pgid := 0
			if m[3] != "" {
				pgid, _ = strconv.Atoi(m[3])
			}
			rows = append(rows, ProcessInfo{Pid: pid, Ppid: ppid, Pgid: pgid})
		}
	}
	return rows
}

// DescendantsOf returns every descendant of root in table, breadth first.
func DescendantsOf(root int, table []ProcessInfo) []int {
	children := make(map[int][]int, len(table))
	for _, p := range table {
		if p.Pid != p.Ppid {
			children[p.Ppid] = append(children[p.Ppid], p.Pid)
		}
	}
	out := []int{}
	seen := map[int]bool{root: true}
	queue := []int{root}
	for len(queue) > 0 {
		next := queue[0]
		queue = queue[1:]
		for _, c := range children[next] {
			if !seen[c] {
				seen[c] = true
				out = append(out, c)
				queue = append(queue, c)
			}
		}
	}
	return out
}

// ProcessTreeSnapshot is an agent's process tree as it was before any signal
// was sent.
type ProcessTreeSnapshot struct {
	// Root is the agent's own pid.
	Root int
	// Members are the descendants of Root plus every other process in Root's
	// own process group (Root itself excluded).
	Members []int
	// OwnGroup reports that Root leads a process group distinct from the
	// host's, so the group may be signalled as a whole (-Root).
	OwnGroup bool
	// RootExited reports that Root had already been reaped when the snapshot
	// was taken (or since): its pid may have been reused, so it is no longer
	// signalled by pid, only what it left behind.
	RootExited bool
}

// SnapshotProcessTree reads root's tree out of table. ownPgid is the host's
// own process group, which is never signalled as a group.
func SnapshotProcessTree(root int, table []ProcessInfo, ownPgid int) ProcessTreeSnapshot {
	snap := ProcessTreeSnapshot{Root: root}
	if root <= 0 {
		return snap
	}
	snap.Members = DescendantsOf(root, table)
	if root > 1 && root != ownPgid {
		seen := make(map[int]bool, len(snap.Members)+1)
		seen[root] = true
		for _, pid := range snap.Members {
			seen[pid] = true
		}
		for _, p := range table {
			if p.Pgid != root {
				continue
			}
			snap.OwnGroup = true
			if p.Pid > 0 && !seen[p.Pid] {
				seen[p.Pid] = true
				snap.Members = append(snap.Members, p.Pid)
			}
		}
	}
	return snap
}

// TreeSignaler delivers a signal: kill=false asks politely (SIGTERM),
// kill=true forces (SIGKILL). A negative pid addresses a process group.
type TreeSignaler func(pid int, kill bool) error

// Signal sends one round of signals to the whole snapshot: the group first
// (when Root leads its own), then every member, then Root. It returns how
// many deliveries succeeded.
func (s ProcessTreeSnapshot) Signal(send TreeSignaler, kill bool) int {
	if send == nil || s.Root <= 0 {
		return 0
	}
	n := 0
	if s.OwnGroup {
		if send(-s.Root, kill) == nil {
			n++
		}
	}
	for _, pid := range s.Members {
		if pid > 1 && send(pid, kill) == nil {
			n++
		}
	}
	if !s.RootExited && send(s.Root, kill) == nil {
		n++
	}
	return n
}

// All returns Root followed by its members.
func (s ProcessTreeSnapshot) All() []int {
	out := make([]int, 0, len(s.Members)+1)
	if s.Root > 0 {
		out = append(out, s.Root)
	}
	return append(out, s.Members...)
}
