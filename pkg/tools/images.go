package tools

import (
	"bytes"
	"encoding/base64"
	"fmt"
	"image"
	"image/color"
	_ "image/gif"
	"image/jpeg"
	"image/png"
	"math"
	"strings"

	"pi-go/pkg/ai"
)

const (
	// DefaultImageMaxBytes is 4.5MB of base64 payload (matching Pi's DEFAULT_MAX_BYTES).
	DefaultImageMaxBytes = int(4.5 * 1024 * 1024)
	// DefaultImageMaxWidth matches Pi's 2000px inline image width limit.
	DefaultImageMaxWidth = 2000
	// DefaultImageMaxHeight matches Pi's 2000px inline image height limit.
	DefaultImageMaxHeight = 2000
	// DefaultJPEGQuality matches Pi's default JPEG quality (80).
	DefaultJPEGQuality = 80
)

// ImageResizeOptions configures automatic inline image downscaling.
type ImageResizeOptions struct {
	MaxWidth    int
	MaxHeight   int
	MaxBytes    int
	JPEGQuality int
}

// ResizedImage describes the result of ResizeImage.
type ResizedImage struct {
	Data           string
	MIMEType       string
	OriginalWidth  int
	OriginalHeight int
	Width          int
	Height         int
	WasResized     bool
}

// ProcessedImage describes a validated (and optionally resized) inline image.
type ProcessedImage struct {
	OK       bool
	Data     string
	MIMEType string
	Hints    []string
	Message  string
}

func resolveResizeOptions(opts *ImageResizeOptions) ImageResizeOptions {
	out := ImageResizeOptions{
		MaxWidth:    DefaultImageMaxWidth,
		MaxHeight:   DefaultImageMaxHeight,
		MaxBytes:    DefaultImageMaxBytes,
		JPEGQuality: DefaultJPEGQuality,
	}
	if opts != nil {
		if opts.MaxWidth > 0 {
			out.MaxWidth = opts.MaxWidth
		}
		if opts.MaxHeight > 0 {
			out.MaxHeight = opts.MaxHeight
		}
		if opts.MaxBytes > 0 {
			out.MaxBytes = opts.MaxBytes
		}
		if opts.JPEGQuality > 0 {
			out.JPEGQuality = opts.JPEGQuality
		}
	}
	return out
}

func normalizeSupportedImageMIME(mimeType string) string {
	base := strings.ToLower(strings.TrimSpace(strings.Split(mimeType, ";")[0]))
	switch base {
	case "image/png":
		return "image/png"
	case "image/jpeg", "image/jpg":
		return "image/jpeg"
	case "image/gif":
		return "image/gif"
	case "image/webp":
		return "image/webp"
	default:
		return ""
	}
}

// parseWebPDimensions extracts width and height from RIFF WEBP headers (VP8, VP8L, VP8X) in pure Go.
func parseWebPDimensions(data []byte) (int, int, bool) {
	if len(data) < 30 || !bytes.Equal(data[:4], []byte("RIFF")) || !bytes.Equal(data[8:12], []byte("WEBP")) {
		return 0, 0, false
	}
	chunk := string(data[12:16])
	switch chunk {
	case "VP8X":
		w := 1 + int(data[24]) | int(data[25])<<8 | int(data[26])<<16
		h := 1 + int(data[27]) | int(data[28])<<8 | int(data[29])<<16
		return w, h, w > 0 && h > 0
	case "VP8L":
		if data[20] != 0x2f {
			return 0, 0, false
		}
		bits := uint32(data[21]) | uint32(data[22])<<8 | uint32(data[23])<<16 | uint32(data[24])<<24
		w := int(bits&0x3fff) + 1
		h := int((bits>>14)&0x3fff) + 1
		return w, h, w > 0 && h > 0
	case "VP8 ":
		if data[23] != 0x9d || data[24] != 0x01 || data[25] != 0x2a {
			return 0, 0, false
		}
		w := int(uint16(data[26])|uint16(data[27])<<8) & 0x3fff
		h := int(uint16(data[28])|uint16(data[29])<<8) & 0x3fff
		return w, h, w > 0 && h > 0
	}
	return 0, 0, false
}

// FormatDimensionNote matches Pi's formatDimensionNote coordinate mapping hint.
func FormatDimensionNote(res ResizedImage) string {
	if !res.WasResized || res.Width <= 0 {
		return ""
	}
	scale := float64(res.OriginalWidth) / float64(res.Width)
	return fmt.Sprintf("[Image: original %dx%d, displayed at %dx%d. Multiply coordinates by %.2f to map to original image.]",
		res.OriginalWidth, res.OriginalHeight, res.Width, res.Height, scale)
}

// scaleBilinear performs pure-Go bilinear/box-filtered RGBA downscaling (CGO_ENABLED=0).
func scaleBilinear(src image.Image, dstW, dstH int) *image.RGBA {
	sb := src.Bounds()
	srcW := sb.Dx()
	srcH := sb.Dy()
	dst := image.NewRGBA(image.Rect(0, 0, dstW, dstH))
	if dstW <= 0 || dstH <= 0 || srcW <= 0 || srcH <= 0 {
		return dst
	}

	xRatio := float64(srcW) / float64(dstW)
	yRatio := float64(srcH) / float64(dstH)

	for dy := 0; dy < dstH; dy++ {
		sy := (float64(dy)+0.5)*yRatio - 0.5
		if sy < 0 {
			sy = 0
		}
		y0 := int(math.Floor(sy))
		y1 := min(y0+1, srcH-1)
		wy := sy - float64(y0)

		for dx := 0; dx < dstW; dx++ {
			sx := (float64(dx)+0.5)*xRatio - 0.5
			if sx < 0 {
				sx = 0
			}
			x0 := int(math.Floor(sx))
			x1 := min(x0+1, srcW-1)
			wx := sx - float64(x0)

			r00, g00, b00, a00 := src.At(sb.Min.X+x0, sb.Min.Y+y0).RGBA()
			r10, g10, b10, a10 := src.At(sb.Min.X+x1, sb.Min.Y+y0).RGBA()
			r01, g01, b01, a01 := src.At(sb.Min.X+x0, sb.Min.Y+y1).RGBA()
			r11, g11, b11, a11 := src.At(sb.Min.X+x1, sb.Min.Y+y1).RGBA()

			lerp := func(c00, c10, c01, c11 uint32) uint8 {
				top := float64(c00)*(1-wx) + float64(c10)*wx
				bot := float64(c01)*(1-wx) + float64(c11)*wx
				val := (top*(1-wy) + bot*wy) / 257.0
				if val < 0 {
					return 0
				}
				if val > 255 {
					return 255
				}
				return uint8(math.Round(val))
			}

			dst.SetRGBA(dx, dy, color.RGBA{
				R: lerp(r00, r10, r01, r11),
				G: lerp(g00, g10, g01, g11),
				B: lerp(b00, b10, b01, b11),
				A: lerp(a00, a10, a01, a11),
			})
		}
	}
	return dst
}

// flattenOpaqueRGBA composites translucent pixels onto white before JPEG encoding.
func flattenOpaqueRGBA(src *image.RGBA) *image.RGBA {
	b := src.Bounds()
	out := image.NewRGBA(b)
	for i := 0; i < len(src.Pix); i += 4 {
		a := uint16(src.Pix[i+3])
		if a == 255 {
			copy(out.Pix[i:i+4], src.Pix[i:i+4])
			continue
		}
		inv := 255 - a
		out.Pix[i] = uint8((uint16(src.Pix[i])*a + 255*inv) / 255)
		out.Pix[i+1] = uint8((uint16(src.Pix[i+1])*a + 255*inv) / 255)
		out.Pix[i+2] = uint8((uint16(src.Pix[i+2])*a + 255*inv) / 255)
		out.Pix[i+3] = 255
	}
	return out
}

// ResizeImage resizes inputBytes to fit within MaxWidth, MaxHeight, and MaxBytes (base64 encoded),
// mirroring @earendil-works/pi-coding-agent/utils/image-resize-core.
func ResizeImage(inputBytes []byte, mimeType string, options *ImageResizeOptions) (*ResizedImage, bool) {
	opts := resolveResizeOptions(options)
	b64Len := base64.StdEncoding.EncodedLen(len(inputBytes))

	if mimeType == "image/webp" {
		if w, h, ok := parseWebPDimensions(inputBytes); ok && w <= opts.MaxWidth && h <= opts.MaxHeight && b64Len < opts.MaxBytes {
			return &ResizedImage{
				Data:           base64.StdEncoding.EncodeToString(inputBytes),
				MIMEType:       "image/webp",
				OriginalWidth:  w,
				OriginalHeight: h,
				Width:          w,
				Height:         h,
				WasResized:     false,
			}, true
		}
	}

	cfg, _, err := image.DecodeConfig(bytes.NewReader(inputBytes))
	if err == nil && cfg.Width <= opts.MaxWidth && cfg.Height <= opts.MaxHeight && b64Len < opts.MaxBytes {
		return &ResizedImage{
			Data:           base64.StdEncoding.EncodeToString(inputBytes),
			MIMEType:       mimeType,
			OriginalWidth:  cfg.Width,
			OriginalHeight: cfg.Height,
			Width:          cfg.Width,
			Height:         cfg.Height,
			WasResized:     false,
		}, true
	}

	srcImg, _, err := image.Decode(bytes.NewReader(inputBytes))
	if err != nil {
		return nil, false
	}
	origW := srcImg.Bounds().Dx()
	origH := srcImg.Bounds().Dy()
	if origW <= 0 || origH <= 0 {
		return nil, false
	}

	targetW := origW
	targetH := origH
	if targetW > opts.MaxWidth {
		targetH = max(1, int(math.Round(float64(targetH*opts.MaxWidth)/float64(targetW))))
		targetW = opts.MaxWidth
	}
	if targetH > opts.MaxHeight {
		targetW = max(1, int(math.Round(float64(targetW*opts.MaxHeight)/float64(targetH))))
		targetH = opts.MaxHeight
	}

	qualities := uniqueInts([]int{opts.JPEGQuality, 85, 70, 55, 40})
	curW, curH := targetW, targetH
	for {
		scaled := scaleBilinear(srcImg, curW, curH)

		type candidate struct {
			b64  string
			mime string
		}
		var best *candidate

		var pngBuf bytes.Buffer
		if png.Encode(&pngBuf, scaled) == nil {
			s := base64.StdEncoding.EncodeToString(pngBuf.Bytes())
			if len(s) < opts.MaxBytes {
				best = &candidate{b64: s, mime: "image/png"}
			}
		}

		flat := flattenOpaqueRGBA(scaled)
		for _, q := range qualities {
			var jpgBuf bytes.Buffer
			if jpeg.Encode(&jpgBuf, flat, &jpeg.Options{Quality: q}) == nil {
				s := base64.StdEncoding.EncodeToString(jpgBuf.Bytes())
				if len(s) < opts.MaxBytes && (best == nil || len(s) < len(best.b64)) {
					best = &candidate{b64: s, mime: "image/jpeg"}
					break
				}
			}
		}

		if best != nil {
			return &ResizedImage{
				Data:           best.b64,
				MIMEType:       best.mime,
				OriginalWidth:  origW,
				OriginalHeight: origH,
				Width:          curW,
				Height:         curH,
				WasResized:     true,
			}, true
		}

		if curW == 1 && curH == 1 {
			break
		}
		nextW := 1
		if curW > 1 {
			nextW = max(1, int(math.Floor(float64(curW)*0.75)))
		}
		nextH := 1
		if curH > 1 {
			nextH = max(1, int(math.Floor(float64(curH)*0.75)))
		}
		if nextW == curW && nextH == curH {
			break
		}
		curW, curH = nextW, nextH
	}
	return nil, false
}

func uniqueInts(in []int) []int {
	seen := make(map[int]bool, len(in))
	out := make([]int, 0, len(in))
	for _, v := range in {
		if v > 0 && v <= 100 && !seen[v] {
			seen[v] = true
			out = append(out, v)
		}
	}
	return out
}

// ProcessImage validates and optionally resizes raw image bytes (matching utils/image-process.ts).
func ProcessImage(data []byte, mimeType string, autoResize bool, opts *ImageResizeOptions) ProcessedImage {
	normMIME := normalizeSupportedImageMIME(mimeType)
	if normMIME == "" {
		normMIME = detectImageMime(data, "")
	}
	if normMIME == "" {
		return ProcessedImage{
			OK:      false,
			Message: "[Image omitted: could not be converted to a supported inline image format.]",
		}
	}
	if !autoResize {
		return ProcessedImage{
			OK:       true,
			Data:     base64.StdEncoding.EncodeToString(data),
			MIMEType: normMIME,
		}
	}
	resized, ok := ResizeImage(data, normMIME, opts)
	if !ok {
		// If the image bytes are already below the inline size limit (e.g. WebP or minimal header fixtures),
		// pass through intact rather than dropping valid small attachments.
		if base64.StdEncoding.EncodedLen(len(data)) < resolveResizeOptions(opts).MaxBytes {
			return ProcessedImage{
				OK:       true,
				Data:     base64.StdEncoding.EncodeToString(data),
				MIMEType: normMIME,
			}
		}
		return ProcessedImage{
			OK:      false,
			Message: "[Image omitted: could not be resized below the inline image size limit.]",
		}
	}
	var hints []string
	if note := FormatDimensionNote(*resized); note != "" {
		hints = append(hints, note)
	}
	return ProcessedImage{
		OK:       true,
		Data:     resized.Data,
		MIMEType: resized.MIMEType,
		Hints:    hints,
	}
}

// NormalizeToolResultImages normalizes image blocks returned by tools (MCP, extensions, custom tools)
// before they enter session history (matching @earendil-works/pi-coding-agent/utils/tool-result-images).
func NormalizeToolResultImages(blocks []ai.ContentBlock, autoResize bool, opts *ImageResizeOptions) []ai.ContentBlock {
	hasImage := false
	for _, b := range blocks {
		if b.Type == ai.ContentImage {
			hasImage = true
			break
		}
	}
	if !hasImage {
		return blocks
	}

	normalized := make([]ai.ContentBlock, 0, len(blocks))
	changed := false
	for _, b := range blocks {
		if b.Type != ai.ContentImage {
			normalized = append(normalized, b)
			continue
		}
		raw, err := base64.StdEncoding.DecodeString(b.Data)
		if err != nil {
			normalized = append(normalized, b)
			continue
		}
		proc := ProcessImage(raw, b.MimeType, autoResize, opts)
		if !proc.OK {
			normalized = append(normalized, b)
			continue
		}
		if proc.Data == b.Data && proc.MIMEType == b.MimeType && len(proc.Hints) == 0 {
			normalized = append(normalized, b)
			continue
		}
		normalized = append(normalized, ai.ImageBlock(proc.Data, proc.MIMEType))
		if len(proc.Hints) > 0 {
			normalized = append(normalized, ai.TextBlock(strings.Join(proc.Hints, "\n")))
		}
		changed = true
	}
	if !changed {
		return blocks
	}
	return normalized
}
