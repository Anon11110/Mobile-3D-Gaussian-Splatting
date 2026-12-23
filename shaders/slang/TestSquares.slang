import RojoRHI;

// Smoke test for the Slang toolchain: writes i * i for each element.
// Matches SquaresRoot in examples/rojo-tests/test_device.cpp.
struct SquaresRoot
{
    rojoRHI::Addr values;
    uint count;
    uint pad;
};

[shader("compute")]
[numthreads(64, 1, 1)]
void squares(uint3 thread : SV_DispatchThreadID)
{
    SquaresRoot root = rojoRHI::root<SquaresRoot>();
    if (thread.x < root.count)
    {
        rojoRHI::store<uint>(root.values, thread.x, thread.x * thread.x);
    }
}
