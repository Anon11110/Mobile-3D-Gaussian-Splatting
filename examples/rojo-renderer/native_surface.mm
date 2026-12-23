#include "native_surface.h"

#import <Cocoa/Cocoa.h>
#import <QuartzCore/CAMetalLayer.h>

#define GLFW_EXPOSE_NATIVE_COCOA
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>

void *GetNativeSurface(GLFWwindow *window)
{
	NSWindow *cocoaWindow = glfwGetCocoaWindow(window);
	NSView   *view        = cocoaWindow.contentView;

	CAMetalLayer *layer = [CAMetalLayer layer];
	layer.contentsScale = cocoaWindow.backingScaleFactor;
	layer.drawableSize  = [view convertSizeToBacking:view.bounds.size];

	view.wantsLayer = YES;
	view.layer      = layer;
	return (__bridge void *) layer;
}
