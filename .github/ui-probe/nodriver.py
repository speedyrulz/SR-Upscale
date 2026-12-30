"""UI probe: the real engine on a PC without an NVIDIA driver, each call in a process of its own."""
import ctypes as C, glob, os, subprocess, sys
res = sys.argv[1]
if len(sys.argv) == 2:
    for what in ('count', 'info', 'skin'):
        r = subprocess.run([sys.executable, __file__, res, what], capture_output=True, text=True)
        print(what, 'exit', hex(r.returncode & 0xffffffff), r.stdout.strip(), r.stderr.strip()[-300:])
    sys.exit(0)
os.add_dll_directory(res)
e = C.CDLL(os.path.join(res, 'srupengine_real.dll')); e.srup_last_error_message.restype = C.c_char_p
if sys.argv[2] == 'count':
    n = C.c_int32(); st = e.srup_device_count(C.byref(n)); print('status', st, 'count', n.value, e.srup_last_error_message())
elif sys.argv[2] == 'info':
    b = (C.c_uint32 * 4096)(); b[0] = 256; print('status', e.srup_device_get_info(0, b), e.srup_last_error_message())
else:
    m = C.c_void_p(); print('status', e.srup_skin_model_load(C.c_wchar_p(glob.glob(os.path.join(res, 'skin', '*.safetensors'))[0]), 0, C.byref(m)), e.srup_last_error_message())
