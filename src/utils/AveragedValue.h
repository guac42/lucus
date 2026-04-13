#ifndef VULKANENGINE_AVERAGEDVALUE_H
#define VULKANENGINE_AVERAGEDVALUE_H

#include <array>


template<typename T, std::size_t Samples = 5>
class AveragedValue {
    std::size_t index{};
    double sum{};
    std::array<T, Samples> list{};

public:
    void sample(T value);

    [[nodiscard]] double average() const;
};

template <typename T, std::size_t S>
void AveragedValue<T, S>::sample(T value) {
    sum -= list[index];
    sum += value;
    list[index] = value;
    index = (index + 1) % S;
}

template <typename T, std::size_t S>
double AveragedValue<T, S>::average() const {
    return sum / S;
}


#endif //VULKANENGINE_AVERAGEDVALUE_H