// Link-offset pad for the code-layout guard (test_code_layout). Each probe executable links this
// file once, compiled with LIBSTATS_LAYOUT_PAD set to 0, 16, 32 or 48, ahead of the static library,
// so the library's code lands at four offsets. The pad is a callable function (nops, then ret) so
// that no linker discards it. x86-64 with a GNU-compatible assembler only; CMake builds it nowhere
// else.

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
__asm__(".text\n"
        ".p2align 6\n"
        ".globl " LIBSTATS_LAYOUT_SYM "\n" LIBSTATS_LAYOUT_SYM ":\n"
        ".space " LIBSTATS_LAYOUT_STR(LIBSTATS_LAYOUT_PAD) " + 63, 0x90\n"
        "ret\n");
