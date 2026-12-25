// Window and RunWindow of window.h on Android: the window of a NativeActivity, on the NDK's android_native_app_glue.
// The system takes the window away on every pause and gives it back on resume, and a rotation changes its size.
// The program keeps its models, renderer, panel and camera through all of it.

#include "window_android.h"
#include "frame_loop.h"
#include "touch.h"
#include "view.h"
#include "window.h"

#include <algorithm>
#include <android/configuration.h>
#include <android/input.h>
#include <android/keycodes.h>
#include <android/native_window.h>
#include <android_native_app_glue.h>
#include <chrono>
#include <imgui.h>
#include <imgui_impl_android.h>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace msplat::rojo::renderer
{

using namespace rojoRHI;

namespace
{

// The longest wait for an event before the next try, after a frame that the swapchain gave no image for
constexpr int kRetryMs = 10;

// Each activity has a thread of its own, and one that is ending can still be there when the next starts.
thread_local android_app *g_app = nullptr;

// What the callbacks act on, for as long as RunWindow runs
struct Run
{
	Device                  &device;
	SceneModels             &models;
	android_app             &app;
	std::optional<Swapchain> swapchain;
	Ui                      *ui      = nullptr;        // Set before the callbacks, which are detached before it goes
	bool                     closing = false;
	std::vector<TouchEvent>  touches;        // Since the last frame, for the camera after NewFrame

	Run(Device &device, SceneModels &models, android_app &app) :
	    device(device), models(models), app(app)
	{}
	Run(const Run &)            = delete;
	Run &operator=(const Run &) = delete;
	~Run()
	{
		Detach();
		DestroySwapchain();
	}

	// The system took the fingers, or the window they were on, away. What they did since the last frame does not
	// count either: it may be of a window of another size.
	void CancelTouches()
	{
		ui->ReleaseTouch();
		touches.clear();
		touches.push_back({TouchAction::Cancel, {}});
	}

	// The callbacks must not outlive what they use
	void Detach()
	{
		app.onAppCmd     = nullptr;
		app.onInputEvent = nullptr;
		app.userData     = nullptr;
	}

	// A swapchain lasts no longer than the window it presents to.
	void DestroySwapchain()
	{
		if (swapchain)
		{
			device.destroy(*swapchain);
			swapchain.reset();
		}
	}
};

// The touch the event is part of, with the fingers that are down after it. Nothing for an event that is no touch,
// as a mouse moving over the window.
std::optional<TouchEvent> ToTouchEvent(const AInputEvent *event)
{
	const int32_t action = AMotionEvent_getAction(event);
	const size_t  index  = static_cast<size_t>((action & AMOTION_EVENT_ACTION_POINTER_INDEX_MASK) >> AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT);
	TouchEvent    touch;
	switch (action & AMOTION_EVENT_ACTION_MASK)
	{
		case AMOTION_EVENT_ACTION_DOWN:
		case AMOTION_EVENT_ACTION_POINTER_DOWN:
			touch.action = TouchAction::Down;
			break;
		case AMOTION_EVENT_ACTION_MOVE:
			touch.action = TouchAction::Move;
			break;
		case AMOTION_EVENT_ACTION_UP:
		case AMOTION_EVENT_ACTION_POINTER_UP:
			touch.action = TouchAction::Up;
			break;
		case AMOTION_EVENT_ACTION_CANCEL:
			touch.action = TouchAction::Cancel;
			break;
		default:
			return std::nullopt;
	}
	for (size_t i = 0; i < AMotionEvent_getPointerCount(event); ++i)
	{
		// The finger that goes up is still in the event
		if (touch.action != TouchAction::Up || i != index)
		{
			touch.down.push_back({AMotionEvent_getPointerId(event, i), AMotionEvent_getX(event, i), AMotionEvent_getY(event, i)});
		}
	}
	return touch;
}

// Runs before the system has the window back, so the swapchain is gone by then, as the presentation rules ask. What
// the last frame found may not be drawn later, since the frame after the pause draws with another camera and
// maybe at another size.
void OnCommand(android_app *app, int32_t command)
{
	Run &run = *static_cast<Run *>(app->userData);
	if (command == APP_CMD_TERM_WINDOW)
	{
		run.DestroySwapchain();
		run.models.Renderer().DropLastResult();
		run.CancelTouches();
		std::cout << "window: the surface is gone" << std::endl;
	}
}

// Dear ImGui gets every touch at once. The camera gets it after the panel's NewFrame, so that the panel that it is
// checked against is the frame's. Back and Escape end the run; other keys, such as volume, are the system's.
int32_t OnInput(android_app *app, AInputEvent *event)
{
	Run &run = *static_cast<Run *>(app->userData);
	if (AInputEvent_getType(event) == AINPUT_EVENT_TYPE_KEY)
	{
		const int32_t key = AKeyEvent_getKeyCode(event);
		if (key != AKEYCODE_BACK && key != AKEYCODE_ESCAPE)
		{
			return 0;
		}
		run.closing = run.closing || AKeyEvent_getAction(event) == AKEY_EVENT_ACTION_DOWN;
		return 1;
	}
	if (AInputEvent_getType(event) != AINPUT_EVENT_TYPE_MOTION)
	{
		return 0;
	}
	ImGui_ImplAndroid_HandleInputEvent(event);
	if (std::optional<TouchEvent> touch = ToTouchEvent(event))
	{
		// Dear ImGui's backend ignores a cancel, which would leave its button down
		if (touch->action == TouchAction::Cancel)
		{
			run.CancelTouches();
		}
		else
		{
			run.touches.push_back(*std::move(touch));
		}
	}
	return 1;
}

// The size of the window, if there is one and the activity is in the foreground; else nothing is to be drawn.
Extent2D DrawableSize(const android_app &app)
{
	if (app.window == nullptr || app.activityState != APP_CMD_RESUME)
	{
		return {};
	}
	return {static_cast<uint32_t>(std::max(ANativeWindow_getWidth(app.window), 0)), static_cast<uint32_t>(std::max(ANativeWindow_getHeight(app.window), 0))};
}

double Seconds()
{
	return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}        // namespace

void SetAndroidApp(android_app *app)
{
	g_app = app;
}

bool ProcessAndroidEvent(int timeoutMs)
{
	android_poll_source *source = nullptr;
	if (ALooper_pollOnce(timeoutMs, nullptr, nullptr, reinterpret_cast<void **>(&source)) < 0)
	{
		return false;
	}
	if (source != nullptr)
	{
		source->process(source->app, source);
	}
	return true;
}

// The manifest names the activity and the system sizes its window, so the size goes unused.
Window::Window(Extent2D)
{
	if (g_app == nullptr)
	{
		throw std::runtime_error("The command-line program has no window on Android; it needs --capture");
	}
}

Window::~Window() = default;

void Window::Show(const std::string &)
{
}

Result<void> RunWindow(Device &device, const Window &, SceneModels &models, const Options &options, const UiInfo &info)
{
	if (g_app == nullptr)
	{
		throw std::runtime_error("The command-line program has no window on Android; it needs --capture");
	}
	android_app &app = *g_app;
	Run          run(device, models, app);

	app::Camera       camera = MakeCamera(options);
	std::optional<Ui> ui(std::in_place, device, nullptr, info, !options.noUi, DensityScale(static_cast<uint32_t>(AConfiguration_getDensity(app.config))));
	// After the Ui, which the callbacks use
	run.ui           = &*ui;
	app.userData     = &run;
	app.onAppCmd     = OnCommand;
	app.onInputEvent = OnInput;

	FrameLoop    frames(device, models, options, *ui, camera);
	Touch        touch;
	Extent2D     extent{};
	bool         idle   = true;         // Nothing was drawn since the clock last started
	bool         missed = false;        // The last frame presented nothing
	bool         pause  = false;        // It did, and nothing was waited for since
	Result<void> made;                  // Of the swapchain
	while (!run.closing && !app.destroyRequested && !frames.Finished())
	{
		const Extent2D size     = DrawableSize(app);
		const bool     drawable = size.width > 0 && size.height > 0;
		idle                    = idle || !drawable;
		// With nothing to draw to, this waits for an event instead of spinning. What an event changes is looked at
		// before the next one is waited for. After a frame that presented nothing, it waits a little, once, so that
		// a stream of events does not put off the next try.
		const int wait = !drawable ? -1 : std::exchange(pause, false) ? kRetryMs :
		                                                                0;
		if (ProcessAndroidEvent(wait) || !drawable)
		{
			continue;
		}

		const double time = Seconds();
		if (std::exchange(idle, false))
		{
			// What the stretch without frames lasted is no time step
			frames.Restart(time);
		}
		if (!run.swapchain)
		{
			// A new swapchain takes the size of the window
			Result<Swapchain> created = CreateSwapchain(device, app.window);
			if (!created)
			{
				made = std::unexpected(std::move(created.error()));
				break;
			}
			run.swapchain = *created;
			extent        = size;
			SetAspect(camera, extent);
			std::cout << "window: a surface of " << size.width << "x" << size.height << " arrived" << std::endl;
		}
		else if (size.width != extent.width || size.height != extent.height)
		{
			// A rotation. The fingers that are down have not moved over the new size.
			run.swapchain->resize(size);
			extent = size;
			SetAspect(camera, extent);
			run.CancelTouches();
		}
		else if (missed)
		{
			// The swapchain may be out of date though the size is the same, and resize makes it anew. It is not
			// destroyed here: a window that is about to go would refuse a new one.
			run.swapchain->resize(size);
		}

		frames.Begin(extent, time);
		for (const TouchEvent &event : run.touches)
		{
			const bool onPanel = !event.down.empty() && ui->Covers(event.down.front().x, event.down.front().y);
			touch.Handle(camera, event, onPanel, static_cast<float>(extent.height));
		}
		run.touches.clear();
		const uint32_t presented = frames.Presented();
		if (!frames.Draw(*run.swapchain, extent))
		{
			break;
		}
		missed = frames.Presented() == presented;
		pause  = missed;
	}
	frames.Report(extent);

	run.Detach();
	ui.reset();        // Before the device goes
	run.DestroySwapchain();
	return made ? frames.Resized() : made;
}

}        // namespace msplat::rojo::renderer
