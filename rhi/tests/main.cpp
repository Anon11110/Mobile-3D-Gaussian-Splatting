#include "test_framework.h"
#include <chrono>
#include <iomanip>
#ifdef _WIN32
#include <cstdlib>
#endif

namespace rhi {
namespace test {

// Global test registry
std::vector<Test> g_tests;

int run_tests(const std::string& filter = "all") {
    int passed = 0;
    int failed = 0;

    std::cout << "Running RHI Tests" << std::endl;
    std::cout << "=================" << std::endl;

    for (const auto& test : g_tests) {
        // Simple filter: run all tests if filter is "all" or test name contains filter
        if (filter != "all" && test.name.find(filter) == std::string::npos) {
            continue;
        }

        std::cout << "Running: " << std::setw(50) << std::left << test.name << " ... ";
        std::cout.flush();

        auto start = std::chrono::high_resolution_clock::now();
        bool result = false;

        try {
            result = test.test_func();
        } catch (const std::exception& e) {
            std::cout << "FAILED (exception: " << e.what() << ")" << std::endl;
            failed++;
            continue;
        } catch (...) {
            std::cout << "FAILED (unknown exception)" << std::endl;
            failed++;
            continue;
        }

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

        if (result) {
            std::cout << "PASSED (" << duration.count() << " μs)" << std::endl;
            passed++;
        } else {
            std::cout << "FAILED" << std::endl;
            failed++;
        }
    }

    std::cout << std::endl;
    std::cout << "=================" << std::endl;
    std::cout << "Test Results: " << passed << " passed, " << failed << " failed" << std::endl;

    return failed > 0 ? 1 : 0;
}

} // namespace test
} // namespace rhi

int main(int argc, char* argv[]) {
#ifdef _WIN32
    // A Debug build shows a dialog on abort(), which would block an unattended run
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    _set_error_mode(_OUT_TO_STDERR);
#endif

    std::string filter = "all";

    // Simple command line parsing
    if (argc > 1) {
        filter = argv[1];
    }

    if (filter == "--help" || filter == "-h") {
        std::cout << "Usage: " << argv[0] << " [test_filter]" << std::endl;
        std::cout << "  test_filter: Run only tests containing this string (default: all)" << std::endl;
        return 0;
    }

    return rhi::test::run_tests(filter);
}