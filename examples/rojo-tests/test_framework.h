#pragma once

#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace msplat
{
namespace test
{

// Simple test framework
struct Test
{
	std::string           name;
	std::function<bool()> test_func;

	Test(const std::string &n, std::function<bool()> f) :
	    name(n), test_func(f)
	{}
};

extern std::vector<Test> g_tests;

// Test registration macro
#define ROJO_TEST(name)                                        \
	bool        test_##name();                                 \
	static bool register_##name = []() {                       \
		msplat::test::g_tests.push_back({#name, test_##name}); \
		return true;                                           \
	}();                                                       \
	bool test_##name()

// Test assertion helpers
#define ROJO_ASSERT(condition)                                                                              \
	if (!(condition))                                                                                       \
	{                                                                                                       \
		std::cerr << "Assertion failed: " #condition << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
		return false;                                                                                       \
	}

#define ROJO_ASSERT_EQ(expected, actual)                                                    \
	if ((expected) != (actual))                                                             \
	{                                                                                       \
		std::cerr << "Assertion failed: expected " << (expected) << " but got " << (actual) \
		          << " at " << __FILE__ << ":" << __LINE__ << std::endl;                    \
		return false;                                                                       \
	}

#define ROJO_ASSERT_NE(expected, actual)                                 \
	if ((expected) == (actual))                                          \
	{                                                                    \
		std::cerr << "Assertion failed: expected != " << (expected)      \
		          << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
		return false;                                                    \
	}

#define ROJO_ASSERT_NULL(ptr)                                                                              \
	if ((ptr) != nullptr)                                                                                  \
	{                                                                                                      \
		std::cerr << "Assertion failed: expected nullptr at " << __FILE__ << ":" << __LINE__ << std::endl; \
		return false;                                                                                      \
	}

#define ROJO_ASSERT_NOT_NULL(ptr)                                                                              \
	if ((ptr) == nullptr)                                                                                      \
	{                                                                                                          \
		std::cerr << "Assertion failed: expected non-nullptr at " << __FILE__ << ":" << __LINE__ << std::endl; \
		return false;                                                                                          \
	}

}        // namespace test
}        // namespace msplat