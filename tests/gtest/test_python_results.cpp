#include <gtest/gtest.h>

#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string result_for(const std::string& key) {
    std::ifstream source("python-results.txt");
    if (!source) {
        throw std::runtime_error("Cannot read python-results.txt. Run the tests through CTest.");
    }
    const std::string prefix = key + ' ';
    std::string line;
    while (std::getline(source, line)) {
        if (line.compare(0, prefix.size(), prefix) == 0) {
            return line.substr(prefix.size());
        }
    }
    throw std::runtime_error("Missing Python result: " + key);
}

template <typename T>
std::vector<T> numbers_for(const std::string& key) {
    std::istringstream input(result_for(key));
    return {std::istream_iterator<T>(input), std::istream_iterator<T>()};
}

TEST(Preprocessing, HorizontalErosion) {
    const std::vector<int> expected = {1, 1, 1, 2, 3, 3, 4, 4, 2, 0, 0, 0};
    EXPECT_EQ(numbers_for<int>("erosion"), expected);
}

TEST(Preprocessing, VerticalDilation) {
    const std::vector<int> expected = {9, 7, 5, 8, 9, 7, 5, 8, 6, 7, 4, 8};
    EXPECT_EQ(numbers_for<int>("dilation"), expected);
}

TEST(Preprocessing, SobelRampWithReflectedBorders) {
    const std::vector<int> expected = {0, 80, 80, 0, 0, 80, 80, 0, 0, 80, 80, 0};
    EXPECT_EQ(numbers_for<int>("sobel"), expected);
}

TEST(Detection, IntersectionOverUnion) {
    const auto values = numbers_for<double>("iou");
    ASSERT_EQ(values.size(), 3u);
    EXPECT_DOUBLE_EQ(values[0], 1.0);
    EXPECT_NEAR(values[1], 1.0 / 3.0, 1e-9);
    EXPECT_DOUBLE_EQ(values[2], 0.0);
}

TEST(Recognition, CorrectsConfusableLettersAtDigitPositions) {
    EXPECT_EQ(result_for("ocr_digits"), "30F12845 1");
}

TEST(Recognition, CorrectsZeroAtSeriesPosition) {
    EXPECT_EQ(result_for("ocr_series"), "30D12345 1");
}

TEST(Recognition, RejectsInvalidRegionCode) {
    EXPECT_EQ(result_for("ocr_invalid_region"), "00F12345 0");
}

}  // namespace
