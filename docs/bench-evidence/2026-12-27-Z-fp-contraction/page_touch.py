import ctypes as C, ctypes.wintypes as W, sys, struct, subprocess
k=C.WinDLL('kernel32',use_last_error=True); nt=C.WinDLL('ntdll')
class SI(C.Structure): _fields_=[('cb',W.DWORD),('r',W.LPWSTR),('d',W.LPWSTR),('t',W.LPWSTR)]+[(n,W.DWORD) for n in'x y xs ys xc yc fa fl'.split()]+[('sw',W.WORD),('r2',W.WORD),('lp',C.c_void_p)]+[(n,W.HANDLE) for n in('i','o','e')]
class PI(C.Structure): _fields_=[('p',W.HANDLE),('t',W.HANDLE),('pid',W.DWORD),('tid',W.DWORD)]
class PBI(C.Structure): _fields_=[('a',C.c_void_p),('peb',C.c_void_p),('b',C.c_void_p*4)]
k.ReadProcessMemory.argtypes=[W.HANDLE,C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p]
def run(exe,sections):
    """Start exe suspended, read one byte per page of the named sections, resume, return its first Gaussian PDF V row."""
    import msvcrt,os,tempfile
    f=tempfile.TemporaryFile(); h=msvcrt.get_osfhandle(f.fileno()); os.set_handle_inheritable(h,True)
    s=SI(); s.cb=C.sizeof(s); s.fl=0x100; s.o=s.e=h; p=PI()
    assert k.CreateProcessW(exe,None,None,None,True,4,None,None,C.byref(s),C.byref(p)),C.get_last_error()
    b=PBI(); nt.NtQueryInformationProcess(W.HANDLE(p.p),0,C.byref(b),C.sizeof(b),None)
    def rd(a,n):
        z=C.create_string_buffer(n); assert k.ReadProcessMemory(p.p,a,z,n,None),C.get_last_error(); return z.raw
    base=struct.unpack('<Q',rd(b.peb+0x10,8))[0]; e=struct.unpack('<I',rd(base+0x3c,4))[0]; hd=rd(base+e,24); n=struct.unpack('<H',hd[6:8])[0]; o=struct.unpack('<H',hd[20:22])[0]; pages=0
    for i in range(n):
        x=rd(base+e+24+o+40*i,40); nm=x[:8].strip(b'\0').decode(); vs,va=struct.unpack('<II',x[8:16])
        if nm in sections:
            for q in range(0,vs,4096): rd(base+va+q,1); pages+=1
    k.ResumeThread(p.t)
    import time; t=time.time()
    while time.time()-t<20:
        time.sleep(.3); f.seek(0); L=[l for l in f.read().decode().splitlines() if l.startswith("gaussian,0,V")]
        if L and time.time()-t>1.2: break
        if k.WaitForSingleObject(p.p,0)==0: f.seek(0); L=[l for l in f.read().decode().splitlines() if l.startswith("gaussian,0,V")]; break
    k.TerminateProcess(p.p,0); return L,pages
for sec in ((),(".rdata",))*6: print(sec or "nothing read",*run(sys.argv[1],sec))
