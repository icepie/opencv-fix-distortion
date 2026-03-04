#include <iostream>
#include <opencv2/opencv.hpp>

int main() {
  std::cout << "OpenCV version: " << CV_VERSION << std::endl;

  // Create a black canvas and draw a few shapes/text as test content.
  cv::Mat canvas(480, 640, CV_8UC3, cv::Scalar(0, 0, 0));
  cv::rectangle(canvas, cv::Rect(80, 80, 200, 120), cv::Scalar(0, 255, 0), 2);
  cv::circle(canvas, cv::Point(420, 180), 70, cv::Scalar(255, 0, 0), 3);
  cv::line(canvas, cv::Point(50, 420), cv::Point(590, 420), cv::Scalar(0, 255, 255), 2);
  cv::putText(
      canvas,
      "OpenCV C++ Demo",
      cv::Point(140, 300),
      cv::FONT_HERSHEY_SIMPLEX,
      1.0,
      cv::Scalar(255, 255, 255),
      2
  );

  cv::Mat gray;
  cv::cvtColor(canvas, gray, cv::COLOR_BGR2GRAY);

  cv::Mat edges;
  cv::Canny(gray, edges, 80, 180);

  const bool ok1 = cv::imwrite("output_original.png", canvas);
  const bool ok2 = cv::imwrite("output_edges.png", edges);

  if (!ok1 || !ok2) {
    std::cerr << "Failed to save output images." << std::endl;
    return 1;
  }

  std::cout << "Saved: output_original.png" << std::endl;
  std::cout << "Saved: output_edges.png" << std::endl;
  std::cout << "Demo finished successfully." << std::endl;
  return 0;
}
