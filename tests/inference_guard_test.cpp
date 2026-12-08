#include "worker/inference.hpp"

#include <exception>
#include <iostream>
#include <string>
#include <string_view>

namespace
{

int failures = 0;

void check(bool condition, const char *expression, int line)
{
    if (!condition)
    {
        std::cerr << "FAIL line " << line << ": " << expression << '\n';
        ++failures;
    }
}

#define CHECK(expression) check((expression), #expression, __LINE__)

void expect_cuda_guard(int gpu_layers)
{
    try
    {
        shard::InferenceEngine engine("/nonexistent/model.gguf", 2048, 1, 1, gpu_layers);
        CHECK(false);
    }
    catch (const std::exception &error)
    {
        CHECK(std::string_view(error.what()).find("no CUDA support") != std::string_view::npos);
    }
}

} // namespace

int main()
{
    // A CPU build must reject any offload request before touching the model.
    expect_cuda_guard(1);
    expect_cuda_guard(-1);
    if (failures == 0)
    {
        std::cout << "inference guard tests passed\n";
    }
    return failures == 0 ? 0 : 1;
}
