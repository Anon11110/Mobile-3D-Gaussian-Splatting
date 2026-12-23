#pragma once

#ifdef _MSC_VER
#include <cstdlib>
#ifdef _DEBUG
#include <crtdbg.h>
#include <cstring>
#include <io.h>
#endif
#endif

namespace rhi {
namespace test {

#if defined(_MSC_VER) && defined(_DEBUG)
// Failed _ASSERTE, iterator and run-time checks arrive here. Returning would let the program go on and exit 0.
inline int __cdecl end_on_report(int type, char* message, int*) {
    if (type == _CRT_WARN) {
        return 0;  // Not handled: the CRT treats it as usual
    }
    static bool reported = false;  // The CRT holds its debug lock around hooks
    if (!reported) {
        reported = true;
        // Straight to file descriptor 2: stdio takes the stream lock and may allocate, which can deadlock while
        // another thread holds the debug heap lock to report heap corruption
        _write(2, message, static_cast<unsigned int>(std::strlen(message)));
    }
    std::_Exit(3);  // The code abort() gives; runs no destructors or atexit handlers
}
#endif

// A Debug MSVC build reports failures in a dialog, which would block an unattended run
inline void disable_failure_dialogs() {
#ifdef _MSC_VER
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    _set_error_mode(_OUT_TO_STDERR);
#ifdef _DEBUG
    _CrtSetReportHook2(_CRT_RPTHOOK_INSTALL, end_on_report);
#endif
#endif
}

} // namespace test
} // namespace rhi
