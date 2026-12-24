#pragma once

// This header includes Windows.h once, without its min, max and CreateSemaphore
// macros.

#ifdef _WIN32

#	ifndef WIN32_LEAN_AND_MEAN
#		define WIN32_LEAN_AND_MEAN
#	endif
#	ifndef NOMINMAX
#		define NOMINMAX
#	endif

#	include <Windows.h>

#	ifdef CreateSemaphore
#		undef CreateSemaphore
#	endif
#	ifdef CreateSemaphoreA
#		undef CreateSemaphoreA
#	endif
#	ifdef CreateSemaphoreW
#		undef CreateSemaphoreW
#	endif

#endif        // _WIN32