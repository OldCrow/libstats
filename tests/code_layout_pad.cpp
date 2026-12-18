// Link-offset pad for the code-layout guard (test_code_layout). Each probe executable links this
// file once, compiled with LIBSTATS_LAYOUT_PAD set to 0, 16, 32 or 48, ahead of the static library,
// so the library's code lands at four offsets. The pad is a callable function (nops, then ret) so
// that no linker discards it. x86-64 and AArch64, with a GNU-compatible assembler (not cl.exe);
// CMake builds it nowhere else.

#ifndef LIBSTATS_LAYOUT_PAD
    #error "LIBSTATS_LAYOUT_PAD must be defined"
#endif

#define LIBSTATS_LAYOUT_STR2(x) #x
#define LIBSTATS_LAYOUT_STR(x) LIBSTATS_LAYOUT_STR2(x)

#if defined(__APPLE__)
    #define LIBSTATS_LAYOUT_SYM "_libstats_layout_pad"
#else
    #define LIBSTATS_LAYOUT_SYM "libstats_layout_pad"
#endif

// 64-byte aligned start, then 64 + LIBSTATS_LAYOUT_PAD bytes: everything linked after this object
// moves by LIBSTATS_LAYOUT_PAD modulo 64.
#if defined(__x86_64__) || defined(_M_X64)
__asm__(".text\n"
        ".p2align 6\n"
        ".globl " LIBSTATS_LAYOUT_SYM "\n" LIBSTATS_LAYOUT_SYM ":\n"
        ".space " LIBSTATS_LAYOUT_STR(LIBSTATS_LAYOUT_PAD) " + 63, 0x90\n"  // one-byte nops
        "ret\n");                                                           // 1 byte
#elif defined(__aarch64__) || defined(_M_ARM64)
__asm__(".text\n"
        ".p2align 6\n"
        ".globl " LIBSTATS_LAYOUT_SYM "\n" LIBSTATS_LAYOUT_SYM ":\n"
        ".rept (" LIBSTATS_LAYOUT_STR(LIBSTATS_LAYOUT_PAD) " + 60) / 4\n"  // 4-byte nops
        "nop\n"
        ".endr\n"
        "ret\n");  // 4 bytes
#else
    #error "code_layout_pad.cpp: x86-64 or AArch64 only"
#endif
