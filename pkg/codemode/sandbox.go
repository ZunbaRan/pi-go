package codemode

import (
	"context"
	"crypto/rand"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tetratelabs/wazero"
	"github.com/tetratelabs/wazero/api"
	"github.com/tetratelabs/wazero/imports/wasi_snapshot_preview1"
)

// SandboxOutputItem represents one text, console, or image item produced by a script.
type SandboxOutputItem struct {
	Type     string // "text" or "image"
	Text     string
	Console  bool
	Data     string // base64 image data
	MimeType string
}

// SandboxErrorKind categorizes a sandbox script failure.
type SandboxErrorKind string

const (
	ErrorKindScript  SandboxErrorKind = "script"
	ErrorKindTimeout SandboxErrorKind = "timeout"
	ErrorKindAborted SandboxErrorKind = "aborted"
	ErrorKindSandbox SandboxErrorKind = "sandbox"
)

// SandboxError describes why a script failed.
type SandboxError struct {
	Kind    SandboxErrorKind
	Name    string
	Message string
	Stack   string
}

// SandboxStoreWrites records store(k, v) mutations committed on successful completion.
type SandboxStoreWrites struct {
	Set    map[string]any `json:"set"`
	Delete []string       `json:"delete"`
}

// SandboxResult is the outcome of a single SandboxRun execution.
type SandboxResult struct {
	OK          bool
	Value       any
	HasValue    bool
	Output      []SandboxOutputItem
	StoreWrites SandboxStoreWrites
	Error       *SandboxError
}

// SandboxTool binds a host tool into the QuickJS `tools.<name>(args)` namespace.
type SandboxTool struct {
	Name        string
	JSName      string
	Description string
	Execute     func(ctx context.Context, args any) (any, error)
}

// SandboxGlobal binds a host global function (e.g. searchTools, describeTool) into QuickJS.
type SandboxGlobal struct {
	Name    string
	Spread  bool
	Execute func(ctx context.Context, args any) (any, error)
}

// SandboxRunConfig configures one QuickJS script run.
type SandboxRunConfig struct {
	Code              string
	Tools             []SandboxTool
	Globals           []SandboxGlobal
	Store             map[string]any // initial key -> value
	PendingNamespaces []string
	ExecutePending    func(ctx context.Context, targetName string, args any) (any, error)
	Timeout           time.Duration
	MemoryLimitBytes  uint32
}

type vmEngine struct {
	rt       wazero.Runtime
	compiled wazero.CompiledModule
}

var (
	engineOnce sync.Once
	engineInst *vmEngine
	engineErr  error
)

func getEngine() (*vmEngine, error) {
	engineOnce.Do(func() {
		ctx := context.Background()
		rt := wazero.NewRuntime(ctx)
		if _, err := wasi_snapshot_preview1.Instantiate(ctx, rt); err != nil {
			engineErr = fmt.Errorf("instantiate WASI: %w", err)
			return
		}
		// Register "env" host functions using per-call context attachment so compiled
		// QuickJS module can be safely instantiated across concurrent goroutines!
		_, err := rt.NewHostModuleBuilder("env").
			NewFunctionBuilder().WithFunc(envHostCall).Export("host_call").
			NewFunctionBuilder().WithFunc(envHostInterrupt).Export("host_interrupt").
			NewFunctionBuilder().WithFunc(envHostPromiseRejection).Export("host_promise_rejection").
			NewFunctionBuilder().WithFunc(envHostModuleNormalize).Export("host_module_normalize").
			NewFunctionBuilder().WithFunc(envHostModuleLoad).Export("host_module_load").
			NewFunctionBuilder().WithFunc(envHostGetTimezoneOffset).Export("host_get_timezone_offset").
			Instantiate(ctx)
		if err != nil {
			engineErr = fmt.Errorf("instantiate env host module: %w", err)
			return
		}
		compiled, err := rt.CompileModule(ctx, quickjsWasmBytes)
		if err != nil {
			engineErr = fmt.Errorf("compile quickjs.wasm: %w", err)
			return
		}
		engineInst = &vmEngine{rt: rt, compiled: compiled}
	})
	return engineInst, engineErr
}

type vmCtxKey struct{}

type settleMsg struct {
	id      int
	ok      bool
	payload *string
}

type activeVM struct {
	ctx         context.Context
	mod         api.Module
	interrupted atomic.Bool

	// Cached export functions
	fnMalloc            api.Function
	fnFree              api.Function
	fnGetUndefined      api.Function
	fnGetTrue           api.Function
	fnGetFalse          api.Function
	fnNewString         api.Function
	fnNewNumber         api.Function
	fnNewHostFunction   api.Function
	fnNewError          api.Function
	fnSetPropString     api.Function
	fnGetPropString     api.Function
	fnEval              api.Function
	fnCall              api.Function
	fnThrow             api.Function
	fnIsException       api.Function
	fnGetException      api.Function
	fnIsUndefined       api.Function
	fnGetBool           api.Function
	fnGetFloat64        api.Function
	fnGetStringLen      api.Function
	fnFreeCString       api.Function
	fnDupValue          api.Function
	fnFreeValue         api.Function
	fnIsJobPending      api.Function
	fnExecutePendingJob api.Function

	undefPtr uint32
	truePtr  uint32
	falsePtr uint32

	bridgeCb func(args []uint32) uint32
}

func vmFromCtx(ctx context.Context) *activeVM {
	v, _ := ctx.Value(vmCtxKey{}).(*activeVM)
	return v
}

func envHostCall(ctx context.Context, mod api.Module, namePtr, nameLen, _ /*thisPtr*/, argc, argvPtr uint32) uint32 {
	vm := vmFromCtx(ctx)
	if vm == nil {
		return 0
	}
	nameBytes, ok := mod.Memory().Read(namePtr, nameLen)
	if !ok {
		return 0
	}
	if string(nameBytes) != "bridge" || vm.bridgeCb == nil {
		return 0
	}
	argPtrs := make([]uint32, argc)
	for i := uint32(0); i < argc; i++ {
		p, ok := mod.Memory().ReadUint32Le(argvPtr + i*4)
		if ok {
			argPtrs[i] = p
		}
	}
	resPtr := vm.bridgeCb(argPtrs)
	if resPtr == 0 {
		return 0
	}
	dupRes, err := vm.fnDupValue.Call(ctx, uint64(resPtr))
	if err != nil || len(dupRes) == 0 {
		return 0
	}
	return uint32(dupRes[0])
}

func envHostInterrupt(ctx context.Context) int32 {
	vm := vmFromCtx(ctx)
	if vm != nil && vm.interrupted.Load() {
		return 1
	}
	return 0
}

func envHostPromiseRejection(ctx context.Context, promisePtr, reasonPtr uint32, _ int32) {
	vm := vmFromCtx(ctx)
	if vm == nil {
		return
	}
	if promisePtr != 0 {
		_, _ = vm.fnFreeValue.Call(ctx, uint64(promisePtr))
	}
	if reasonPtr != 0 {
		_, _ = vm.fnFreeValue.Call(ctx, uint64(reasonPtr))
	}
}

func envHostModuleNormalize(_ context.Context, _, _ uint32) uint32 { return 0 }
func envHostModuleLoad(_ context.Context, _, _ uint32) uint32      { return 0 }

func envHostGetTimezoneOffset(_ context.Context, hi, lo int32) int32 {
	secs := (int64(hi) << 32) | int64(uint32(lo))
	_, offset := time.Unix(secs, 0).Zone()
	return int32(offset)
}

func (vm *activeVM) writeCString(s string) (uint32, uint32, error) {
	b := []byte(s)
	res, err := vm.fnMalloc.Call(vm.ctx, uint64(len(b)+1))
	if err != nil {
		return 0, 0, err
	}
	ptr := uint32(res[0])
	if ptr == 0 {
		return 0, 0, fmt.Errorf("wasm_malloc failed")
	}
	if !vm.mod.Memory().Write(ptr, b) || !vm.mod.Memory().WriteByte(ptr+uint32(len(b)), 0) {
		return 0, 0, fmt.Errorf("wasm memory write out of bounds")
	}
	return ptr, uint32(len(b)), nil
}

func (vm *activeVM) freeMem(ptr uint32) {
	if ptr != 0 {
		_, _ = vm.fnFree.Call(vm.ctx, uint64(ptr))
	}
}

func (vm *activeVM) freeVal(valPtr uint32) {
	if valPtr == 0 || valPtr == vm.undefPtr || valPtr == vm.truePtr || valPtr == vm.falsePtr {
		return
	}
	_, _ = vm.fnFreeValue.Call(vm.ctx, uint64(valPtr))
}

func (vm *activeVM) newJSString(s string) (uint32, error) {
	ptr, length, err := vm.writeCString(s)
	if err != nil {
		return 0, err
	}
	defer vm.freeMem(ptr)
	res, err := vm.fnNewString.Call(vm.ctx, uint64(ptr), uint64(length))
	if err != nil {
		return 0, err
	}
	return uint32(res[0]), nil
}

func (vm *activeVM) newJSNumber(n float64) (uint32, error) {
	res, err := vm.fnNewNumber.Call(vm.ctx, math.Float64bits(n))
	if err != nil {
		return 0, err
	}
	return uint32(res[0]), nil
}

func (vm *activeVM) isUndefined(valPtr uint32) bool {
	if valPtr == 0 || valPtr == vm.undefPtr {
		return true
	}
	res, err := vm.fnIsUndefined.Call(vm.ctx, uint64(valPtr))
	return err == nil && len(res) > 0 && res[0] != 0
}

func (vm *activeVM) toBool(valPtr uint32) bool {
	res, err := vm.fnGetBool.Call(vm.ctx, uint64(valPtr))
	return err == nil && len(res) > 0 && res[0] != 0
}

func (vm *activeVM) toFloat64(valPtr uint32) float64 {
	res, err := vm.fnGetFloat64.Call(vm.ctx, uint64(valPtr))
	if err != nil || len(res) == 0 {
		return 0
	}
	return math.Float64frombits(res[0])
}

func (vm *activeVM) toString(valPtr uint32) string {
	lenRes, err := vm.fnMalloc.Call(vm.ctx, 4)
	if err != nil || lenRes[0] == 0 {
		return ""
	}
	lenPtr := uint32(lenRes[0])
	defer vm.freeMem(lenPtr)

	cRes, err := vm.fnGetStringLen.Call(vm.ctx, uint64(valPtr), uint64(lenPtr))
	if err != nil || cRes[0] == 0 {
		return ""
	}
	cstrPtr := uint32(cRes[0])
	defer func() { _, _ = vm.fnFreeCString.Call(vm.ctx, uint64(cstrPtr)) }()

	strLen, ok := vm.mod.Memory().ReadUint32Le(lenPtr)
	if !ok {
		return ""
	}
	raw, ok := vm.mod.Memory().Read(cstrPtr, strLen)
	if !ok {
		return ""
	}
	return string(raw)
}

func (vm *activeVM) getProp(objPtr uint32, prop string) (uint32, error) {
	p, _, err := vm.writeCString(prop)
	if err != nil {
		return 0, err
	}
	defer vm.freeMem(p)
	res, err := vm.fnGetPropString.Call(vm.ctx, uint64(objPtr), uint64(p))
	if err != nil {
		return 0, err
	}
	return uint32(res[0]), nil
}

func (vm *activeVM) isException(valPtr uint32) bool {
	res, err := vm.fnIsException.Call(vm.ctx, uint64(valPtr))
	return err == nil && len(res) > 0 && res[0] != 0
}

func (vm *activeVM) extractException() SandboxError {
	excRes, err := vm.fnGetException.Call(vm.ctx)
	if err != nil || len(excRes) == 0 || excRes[0] == 0 {
		return SandboxError{Kind: ErrorKindScript, Name: "Error", Message: "Unknown QuickJS exception"}
	}
	excPtr := uint32(excRes[0])
	defer vm.freeVal(excPtr)

	name := "Error"
	if np, err := vm.getProp(excPtr, "name"); err == nil && np != 0 {
		if !vm.isUndefined(np) {
			name = vm.toString(np)
		}
		vm.freeVal(np)
	}
	msg := ""
	if mp, err := vm.getProp(excPtr, "message"); err == nil && mp != 0 {
		if !vm.isUndefined(mp) {
			msg = vm.toString(mp)
		}
		vm.freeVal(mp)
	}
	if msg == "" {
		msg = vm.toString(excPtr)
	}
	stack := ""
	if sp, err := vm.getProp(excPtr, "stack"); err == nil && sp != 0 {
		if !vm.isUndefined(sp) {
			stack = strings.TrimRight(vm.toString(sp), " \t\r\n")
		}
		vm.freeVal(sp)
	}
	head := name
	if msg != "" {
		head = name + ": " + msg
	}
	if stack != "" {
		stack = head + "\n" + stack
	} else {
		stack = head
	}
	return SandboxError{Kind: ErrorKindScript, Name: name, Message: msg, Stack: stack}
}

func (vm *activeVM) eval(code, filename string) (uint32, *SandboxError) {
	codePtr, codeLen, err := vm.writeCString(code)
	if err != nil {
		return 0, &SandboxError{Kind: ErrorKindSandbox, Message: err.Error()}
	}
	defer vm.freeMem(codePtr)

	fnPtr, _, err := vm.writeCString(filename)
	if err != nil {
		return 0, &SandboxError{Kind: ErrorKindSandbox, Message: err.Error()}
	}
	defer vm.freeMem(fnPtr)

	res, err := vm.fnEval.Call(vm.ctx, uint64(codePtr), uint64(codeLen), uint64(fnPtr), 0)
	if err != nil {
		return 0, &SandboxError{Kind: ErrorKindSandbox, Message: err.Error()}
	}
	valPtr := uint32(res[0])
	if vm.isException(valPtr) {
		vm.freeVal(valPtr)
		exc := vm.extractException()
		return 0, &exc
	}
	return valPtr, nil
}

func (vm *activeVM) call(funcPtr, thisPtr uint32, args ...uint32) (uint32, *SandboxError) {
	var argvPtr uint32
	if len(args) > 0 {
		res, err := vm.fnMalloc.Call(vm.ctx, uint64(len(args)*4))
		if err != nil || res[0] == 0 {
			return 0, &SandboxError{Kind: ErrorKindSandbox, Message: "wasm_malloc argv failed"}
		}
		argvPtr = uint32(res[0])
		defer vm.freeMem(argvPtr)

		buf := make([]byte, len(args)*4)
		for i, a := range args {
			binary.LittleEndian.PutUint32(buf[i*4:], a)
		}
		if !vm.mod.Memory().Write(argvPtr, buf) {
			return 0, &SandboxError{Kind: ErrorKindSandbox, Message: "wasm argv write failed"}
		}
	}
	res, err := vm.fnCall.Call(vm.ctx, uint64(funcPtr), uint64(thisPtr), uint64(len(args)), uint64(argvPtr))
	if err != nil {
		return 0, &SandboxError{Kind: ErrorKindSandbox, Message: err.Error()}
	}
	valPtr := uint32(res[0])
	if vm.isException(valPtr) {
		vm.freeVal(valPtr)
		exc := vm.extractException()
		return 0, &exc
	}
	return valPtr, nil
}

func (vm *activeVM) drainPendingJobs() *SandboxError {
	for {
		pend, err := vm.fnIsJobPending.Call(vm.ctx)
		if err != nil {
			return &SandboxError{Kind: ErrorKindSandbox, Message: err.Error()}
		}
		if len(pend) == 0 || pend[0] == 0 {
			return nil
		}
		execRes, err := vm.fnExecutePendingJob.Call(vm.ctx)
		if err != nil {
			return &SandboxError{Kind: ErrorKindSandbox, Message: err.Error()}
		}
		if int32(execRes[0]) < 0 {
			exc := vm.extractException()
			return &exc
		}
	}
}

// RunSandbox executes cfg.Code inside a fresh, isolated QuickJS-WASI VM instance.
func RunSandbox(parentCtx context.Context, cfg SandboxRunConfig) SandboxResult {
	eng, err := getEngine()
	if err != nil {
		return SandboxResult{
			Error: &SandboxError{Kind: ErrorKindSandbox, Message: err.Error()},
		}
	}

	execCtx, cancelExec := context.WithCancel(parentCtx)
	defer cancelExec()

	var timedOut atomic.Bool
	if cfg.Timeout > 0 {
		timer := time.AfterFunc(cfg.Timeout, func() {
			timedOut.Store(true)
			cancelExec()
		})
		defer timer.Stop()
	}

	vm := &activeVM{}
	// Notice: WASM calls use a non-cancelling Go context so QuickJS unwinds deterministically
	// via `host_interrupt` instead of abrupt mid-C-stack context cancellation!
	wasmCallCtx := context.WithValue(context.Background(), vmCtxKey{}, vm)
	vm.ctx = wasmCallCtx

	stopWatcher := make(chan struct{})
	defer close(stopWatcher)
	go func() {
		select {
		case <-execCtx.Done():
			vm.interrupted.Store(true)
		case <-stopWatcher:
		}
	}()

	modCfg := wazero.NewModuleConfig().
		WithName("").
		WithStartFunctions(). // Reactor: we invoke _initialize explicitly below
		WithStdout(io.Discard).
		WithStderr(io.Discard).
		WithSysWalltime().
		WithSysNanotime().
		WithSysNanosleep().
		WithRandSource(rand.Reader)

	mod, err := eng.rt.InstantiateModule(wasmCallCtx, eng.compiled, modCfg)
	if err != nil {
		return SandboxResult{
			Error: &SandboxError{Kind: ErrorKindSandbox, Message: fmt.Sprintf("instantiate quickjs: %v", err)},
		}
	}
	defer mod.Close(context.Background())
	vm.mod = mod

	// Bind exports
	vm.fnMalloc = mod.ExportedFunction("wasm_malloc")
	vm.fnFree = mod.ExportedFunction("wasm_free")
	vm.fnGetUndefined = mod.ExportedFunction("qjs_get_undefined")
	vm.fnGetTrue = mod.ExportedFunction("qjs_get_true")
	vm.fnGetFalse = mod.ExportedFunction("qjs_get_false")
	vm.fnNewString = mod.ExportedFunction("qjs_new_string")
	vm.fnNewNumber = mod.ExportedFunction("qjs_new_number")
	vm.fnNewHostFunction = mod.ExportedFunction("qjs_new_host_function")
	vm.fnNewError = mod.ExportedFunction("qjs_new_error")
	vm.fnSetPropString = mod.ExportedFunction("qjs_set_prop_string")
	vm.fnGetPropString = mod.ExportedFunction("qjs_get_prop_string")
	vm.fnEval = mod.ExportedFunction("qjs_eval")
	vm.fnCall = mod.ExportedFunction("qjs_call")
	vm.fnThrow = mod.ExportedFunction("qjs_throw")
	vm.fnIsException = mod.ExportedFunction("qjs_is_exception")
	vm.fnGetException = mod.ExportedFunction("qjs_get_exception")
	vm.fnIsUndefined = mod.ExportedFunction("qjs_is_undefined")
	vm.fnGetBool = mod.ExportedFunction("qjs_get_bool")
	vm.fnGetFloat64 = mod.ExportedFunction("qjs_get_float64")
	vm.fnGetStringLen = mod.ExportedFunction("qjs_get_string_len")
	vm.fnFreeCString = mod.ExportedFunction("qjs_free_cstring")
	vm.fnDupValue = mod.ExportedFunction("qjs_dup_value")
	vm.fnFreeValue = mod.ExportedFunction("qjs_free_value")
	vm.fnIsJobPending = mod.ExportedFunction("qjs_is_job_pending")
	vm.fnExecutePendingJob = mod.ExportedFunction("qjs_execute_pending_job")

	if initFn := mod.ExportedFunction("_initialize"); initFn != nil {
		if _, err := initFn.Call(wasmCallCtx); err != nil {
			return SandboxResult{Error: &SandboxError{Kind: ErrorKindSandbox, Message: err.Error()}}
		}
	}
	qjsInitRes, err := mod.ExportedFunction("qjs_init").Call(wasmCallCtx)
	if err != nil || len(qjsInitRes) == 0 || qjsInitRes[0] != 0 {
		return SandboxResult{Error: &SandboxError{Kind: ErrorKindSandbox, Message: "Failed to initialize QuickJS runtime"}}
	}

	memLim := cfg.MemoryLimitBytes
	if memLim == 0 {
		memLim = DefaultMemoryLimitBytes
	}
	_, _ = mod.ExportedFunction("qjs_set_memory_limit").Call(wasmCallCtx, uint64(memLim))
	_, _ = mod.ExportedFunction("qjs_set_max_stack_size").Call(wasmCallCtx, uint64(MaxQuickJSStackSize))
	_, _ = mod.ExportedFunction("qjs_set_interrupt_handler").Call(wasmCallCtx, 1)

	uRes, _ := vm.fnGetUndefined.Call(wasmCallCtx)
	tRes, _ := vm.fnGetTrue.Call(wasmCallCtx)
	fRes, _ := vm.fnGetFalse.Call(wasmCallCtx)
	vm.undefPtr = uint32(uRes[0])
	vm.truePtr = uint32(tRes[0])
	vm.falsePtr = uint32(fRes[0])

	toolsByName := make(map[string]SandboxTool, len(cfg.Tools))
	type wireToolMeta struct {
		Name        string `json:"name"`
		JSName      string `json:"jsName"`
		Description string `json:"description"`
	}
	wireTools := make([]wireToolMeta, len(cfg.Tools))
	for i, tl := range cfg.Tools {
		jsName := tl.JSName
		if jsName == "" {
			jsName = ToIdentifier(tl.Name)
		}
		toolsByName[tl.Name] = tl
		wireTools[i] = wireToolMeta{
			Name:        tl.Name,
			JSName:      jsName,
			Description: tl.Description,
		}
	}

	globalsByName := make(map[string]SandboxGlobal, len(cfg.Globals))
	type wireGlobalMeta struct {
		Name   string `json:"name"`
		Spread bool   `json:"spread"`
	}
	wireGlobals := make([]wireGlobalMeta, len(cfg.Globals))
	for i, gl := range cfg.Globals {
		globalsByName[gl.Name] = gl
		wireGlobals[i] = wireGlobalMeta{Name: gl.Name, Spread: gl.Spread}
	}

	wireStore := make(map[string]string, len(cfg.Store))
	for k, v := range cfg.Store {
		if b, err := json.Marshal(v); err == nil {
			wireStore[k] = string(b)
		}
	}

	toolsJSON, _ := json.Marshal(wireTools)
	globalsJSON, _ := json.Marshal(wireGlobals)
	storeJSON, _ := json.Marshal(wireStore)
	pendingList := cfg.PendingNamespaces
	if pendingList == nil {
		pendingList = []string{}
	}
	pendingJSON, _ := json.Marshal(pendingList)

	var (
		outputs    []SandboxOutputItem
		settled    bool
		finalRes   SandboxResult
		inFlightWG sync.WaitGroup
	)
	settleCh := make(chan settleMsg, 64)

	classifyAbortOrErr := func(fallback SandboxError) *SandboxError {
		if timedOut.Load() {
			return &SandboxError{
				Kind:    ErrorKindTimeout,
				Message: fmt.Sprintf("exceeded %dms limit", cfg.Timeout.Milliseconds()),
			}
		}
		if parentCtx.Err() != nil {
			return &SandboxError{
				Kind:    ErrorKindAborted,
				Message: "Operation aborted",
			}
		}
		return &fallback
	}

	vm.bridgeCb = func(args []uint32) uint32 {
		if len(args) == 0 {
			return vm.undefPtr
		}
		kind := vm.toString(args[0])
		switch kind {
		case "call", "global":
			if len(args) < 3 {
				return vm.undefPtr
			}
			callID := int(vm.toFloat64(args[1]))
			targetName := vm.toString(args[2])
			var rawArgsJSON string
			hasArgs := false
			if len(args) >= 4 && !vm.isUndefined(args[3]) {
				rawArgsJSON = vm.toString(args[3])
				hasArgs = true
			}
			isTool := kind == "call"

			inFlightWG.Add(1)
			go func() {
				defer inFlightWG.Done()
				var parsedArgs any
				if hasArgs && rawArgsJSON != "" {
					_ = json.Unmarshal([]byte(rawArgsJSON), &parsedArgs)
				}
				var val any
				var callErr error
				if isTool {
					if tl, ok := toolsByName[targetName]; ok && tl.Execute != nil {
						val, callErr = tl.Execute(execCtx, parsedArgs)
					} else if cfg.ExecutePending != nil {
						val, callErr = cfg.ExecutePending(execCtx, targetName, parsedArgs)
					} else {
						callErr = fmt.Errorf("Tool %q not found", targetName)
					}
				} else {
					if gl, ok := globalsByName[targetName]; ok && gl.Execute != nil {
						val, callErr = gl.Execute(execCtx, parsedArgs)
					} else {
						callErr = fmt.Errorf("Global %q not found", targetName)
					}
				}
				if callErr != nil {
					errText := callErr.Error()
					settleCh <- settleMsg{id: callID, ok: false, payload: &errText}
					return
				}
				if val == nil {
					settleCh <- settleMsg{id: callID, ok: true, payload: nil}
					return
				}
				b, mErr := json.Marshal(val)
				if mErr != nil {
					errText := mErr.Error()
					settleCh <- settleMsg{id: callID, ok: false, payload: &errText}
					return
				}
				s := string(b)
				settleCh <- settleMsg{id: callID, ok: true, payload: &s}
			}()

		case "output":
			if len(args) >= 3 {
				outKind := vm.toString(args[1])
				switch outKind {
				case "image":
					mime := ""
					if len(args) >= 4 {
						mime = vm.toString(args[3])
					}
					outputs = append(outputs, SandboxOutputItem{
						Type:     "image",
						Data:     vm.toString(args[2]),
						MimeType: mime,
					})
				case "console":
					outputs = append(outputs, SandboxOutputItem{
						Type:    "text",
						Text:    vm.toString(args[2]),
						Console: true,
					})
				default:
					outputs = append(outputs, SandboxOutputItem{
						Type: "text",
						Text: vm.toString(args[2]),
					})
				}
			}

		case "done":
			if settled || len(args) < 2 {
				return vm.undefPtr
			}
			settled = true
			okFlag := vm.toBool(args[1])
			if okFlag {
				finalRes = SandboxResult{
					OK:          true,
					StoreWrites: SandboxStoreWrites{Set: map[string]any{}},
				}
				if len(args) >= 3 && !vm.isUndefined(args[2]) {
					valJSON := vm.toString(args[2])
					var v any
					if json.Unmarshal([]byte(valJSON), &v) == nil {
						finalRes.Value = v
						finalRes.HasValue = true
					}
				}
				if len(args) >= 4 && !vm.isUndefined(args[3]) {
					writesJSON := vm.toString(args[3])
					var rawEntries [][]string
					if json.Unmarshal([]byte(writesJSON), &rawEntries) == nil {
						for _, pair := range rawEntries {
							if len(pair) == 1 {
								finalRes.StoreWrites.Delete = append(finalRes.StoreWrites.Delete, pair[0])
							} else if len(pair) >= 2 {
								var sv any
								if json.Unmarshal([]byte(pair[1]), &sv) == nil {
									finalRes.StoreWrites.Set[pair[0]] = sv
								}
							}
						}
					}
				}
			} else {
				errJSON := ""
				if len(args) >= 3 && !vm.isUndefined(args[2]) {
					errJSON = vm.toString(args[2])
				}
				var parsedErr struct {
					Name    string `json:"name"`
					Message string `json:"message"`
					Stack   string `json:"stack"`
				}
				_ = json.Unmarshal([]byte(errJSON), &parsedErr)
				if parsedErr.Name == "" {
					parsedErr.Name = "Error"
				}
				finalRes = SandboxResult{
					OK:    false,
					Error: classifyAbortOrErr(SandboxError{Kind: ErrorKindScript, Name: parsedErr.Name, Message: parsedErr.Message, Stack: parsedErr.Stack}),
				}
			}
		}
		return vm.undefPtr
	}

	// Create bridge host function and initialize prelude!
	bNamePtr, bNameLen, err := vm.writeCString("bridge")
	if err != nil {
		return SandboxResult{Error: &SandboxError{Kind: ErrorKindSandbox, Message: err.Error()}}
	}
	bridgeRes, err := vm.fnNewHostFunction.Call(wasmCallCtx, uint64(bNamePtr), uint64(bNameLen), 0)
	vm.freeMem(bNamePtr)
	if err != nil {
		return SandboxResult{Error: &SandboxError{Kind: ErrorKindSandbox, Message: err.Error()}}
	}
	bridgeFnPtr := uint32(bridgeRes[0])
	defer vm.freeVal(bridgeFnPtr)

	preludeFnPtr, sErr := vm.eval(preludeSource, "codemode-prelude.js")
	if sErr != nil {
		return SandboxResult{Error: classifyAbortOrErr(*sErr)}
	}
	defer vm.freeVal(preludeFnPtr)

	toolsStrPtr, _ := vm.newJSString(string(toolsJSON))
	globalsStrPtr, _ := vm.newJSString(string(globalsJSON))
	storeStrPtr, _ := vm.newJSString(string(storeJSON))
	pendingStrPtr, _ := vm.newJSString(string(pendingJSON))
	apiPtr, sErr := vm.call(preludeFnPtr, vm.undefPtr, bridgeFnPtr, toolsStrPtr, globalsStrPtr, storeStrPtr, pendingStrPtr)
	vm.freeVal(toolsStrPtr)
	vm.freeVal(globalsStrPtr)
	vm.freeVal(storeStrPtr)
	vm.freeVal(pendingStrPtr)
	if sErr != nil {
		return SandboxResult{Error: classifyAbortOrErr(*sErr)}
	}
	defer vm.freeVal(apiPtr)

	settleFnPtr, _ := vm.getProp(apiPtr, "settle")
	runFnPtr, _ := vm.getProp(apiPtr, "run")
	stalledFnPtr, _ := vm.getProp(apiPtr, "stalled")
	defer vm.freeVal(settleFnPtr)
	defer vm.freeVal(runFnPtr)
	defer vm.freeVal(stalledFnPtr)

	drain := func() *SandboxError {
		if jErr := vm.drainPendingJobs(); jErr != nil {
			return jErr
		}
		stRes, cErr := vm.call(stalledFnPtr, apiPtr)
		if cErr != nil {
			return cErr
		}
		vm.freeVal(stRes)
		return nil
	}

	// Evaluate script wrapped as parameterless async function (sharing line 1 so stack line numbers match,
	// and allowing scripts to declare `const tools = ...` or `const console = ...` without SyntaxError #11878).
	wrappedCode := fmt.Sprintf("(async () => {%s\n})", cfg.Code)
	scriptFnPtr, sErr := vm.eval(wrappedCode, "codemode.js")
	if sErr != nil {
		finalRes.Output = outputs
		finalRes.Error = classifyAbortOrErr(*sErr)
		return finalRes
	}

	runResPtr, sErr := vm.call(runFnPtr, apiPtr, scriptFnPtr)
	vm.freeVal(scriptFnPtr)
	if runResPtr != 0 {
		vm.freeVal(runResPtr)
	}
	if sErr != nil {
		finalRes.Output = outputs
		finalRes.Error = classifyAbortOrErr(*sErr)
		return finalRes
	}

	if dErr := drain(); dErr != nil && !settled {
		finalRes.Output = outputs
		finalRes.Error = classifyAbortOrErr(*dErr)
		cancelExec()
		inFlightWG.Wait()
		return finalRes
	}

	for !settled {
		select {
		case msg := <-settleCh:
			idPtr, _ := vm.newJSNumber(float64(msg.id))
			okPtr := vm.falsePtr
			if msg.ok {
				okPtr = vm.truePtr
			}
			payloadPtr := vm.undefPtr
			if msg.payload != nil {
				payloadPtr, _ = vm.newJSString(*msg.payload)
			}
			rPtr, cErr := vm.call(settleFnPtr, apiPtr, idPtr, okPtr, payloadPtr)
			vm.freeVal(idPtr)
			if payloadPtr != vm.undefPtr {
				vm.freeVal(payloadPtr)
			}
			if rPtr != 0 {
				vm.freeVal(rPtr)
			}
			if cErr != nil && !settled {
				settled = true
				finalRes = SandboxResult{Error: classifyAbortOrErr(*cErr)}
				break
			}
			if dErr := drain(); dErr != nil && !settled {
				settled = true
				finalRes = SandboxResult{Error: classifyAbortOrErr(*dErr)}
				break
			}

		case <-execCtx.Done():
			settled = true
			finalRes = SandboxResult{
				Error: classifyAbortOrErr(SandboxError{Kind: ErrorKindAborted, Message: "Operation aborted"}),
			}
		}
	}

	// Cancel any lingering in-flight nested tool calls before returning!
	cancelExec()
	inFlightWG.Wait()

	finalRes.Output = outputs
	return finalRes
}
