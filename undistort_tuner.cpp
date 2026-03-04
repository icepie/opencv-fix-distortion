#include <algorithm>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>

#include <opencv2/opencv.hpp>

namespace {

struct Options {
  std::string input_path;
  std::string camera_yaml_path;
  int initial_frame = 0;
};

struct Params {
  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  double k1 = 0.0;
  double k2 = 0.0;
  double p1 = 0.0;
  double p2 = 0.0;
  double k3 = 0.0;
  double alpha = 0.0;
};

void PrintUsage() {
  std::cout
      << "Usage:\n"
      << "  opencv_undistort_tuner --input <video_path> [options]\n\n"
      << "Options:\n"
      << "  --camera <yaml>   Load initial camera params from YAML\n"
      << "  --frame <index>   Initial frame index (default: 0)\n"
      << "  --help            Show this help\n\n"
      << "Keys:\n"
      << "  '[' / ']'   previous/next frame\n"
      << "  's'         save current frame and params to files\n"
      << "  'r'         reset sliders to defaults\n"
      << "  'q' or ESC  quit and print current params\n";
}

bool ParseDouble(const std::string& value, double* out) {
  try {
    size_t parsed = 0;
    const double number = std::stod(value, &parsed);
    if (parsed != value.size()) {
      return false;
    }
    *out = number;
    return true;
  } catch (...) {
    return false;
  }
}

bool ParseInt(const std::string& value, int* out) {
  try {
    size_t parsed = 0;
    const long number = std::stol(value, &parsed);
    if (parsed != value.size()) {
      return false;
    }
    if (number < std::numeric_limits<int>::min() || number > std::numeric_limits<int>::max()) {
      return false;
    }
    *out = static_cast<int>(number);
    return true;
  } catch (...) {
    return false;
  }
}

bool ReadNextValue(int argc, char** argv, int* index, std::string* out) {
  if (*index + 1 >= argc) {
    return false;
  }
  *index += 1;
  *out = argv[*index];
  return true;
}

bool ParseArgs(int argc, char** argv, Options* options) {
  if (argc <= 1) {
    PrintUsage();
    return false;
  }

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    std::string value;
    if (arg == "--help") {
      PrintUsage();
      return false;
    } else if (arg == "--input") {
      if (!ReadNextValue(argc, argv, &i, &value)) {
        std::cerr << "Missing value for --input\n";
        return false;
      }
      options->input_path = value;
    } else if (arg == "--camera") {
      if (!ReadNextValue(argc, argv, &i, &value)) {
        std::cerr << "Missing value for --camera\n";
        return false;
      }
      options->camera_yaml_path = value;
    } else if (arg == "--frame") {
      int frame_value = 0;
      if (!ReadNextValue(argc, argv, &i, &value) || !ParseInt(value, &frame_value) || frame_value < 0) {
        std::cerr << "Invalid value for --frame\n";
        return false;
      }
      options->initial_frame = frame_value;
    } else {
      std::cerr << "Unknown argument: " << arg << '\n';
      return false;
    }
  }

  if (options->input_path.empty()) {
    std::cerr << "--input is required\n";
    return false;
  }

  return true;
}

bool LoadFromYaml(const std::string& yaml_path, cv::Mat* camera_matrix, cv::Mat* dist_coeffs) {
  cv::FileStorage fs(yaml_path, cv::FileStorage::READ);
  if (!fs.isOpened()) {
    std::cerr << "Cannot open YAML: " << yaml_path << '\n';
    return false;
  }

  fs["camera_matrix"] >> *camera_matrix;
  if (camera_matrix->empty()) {
    fs["K"] >> *camera_matrix;
  }

  fs["distortion_coefficients"] >> *dist_coeffs;
  if (dist_coeffs->empty()) {
    fs["dist_coeffs"] >> *dist_coeffs;
  }
  if (dist_coeffs->empty()) {
    fs["D"] >> *dist_coeffs;
  }

  if (camera_matrix->empty() || dist_coeffs->empty()) {
    std::cerr << "YAML requires camera_matrix and distortion_coefficients.\n";
    return false;
  }
  if (camera_matrix->rows != 3 || camera_matrix->cols != 3) {
    std::cerr << "camera_matrix must be 3x3.\n";
    return false;
  }

  if (camera_matrix->type() != CV_64F) {
    camera_matrix->convertTo(*camera_matrix, CV_64F);
  }
  if (dist_coeffs->type() != CV_64F) {
    dist_coeffs->convertTo(*dist_coeffs, CV_64F);
  }

  return true;
}

void BuildDefaultParams(const cv::Size& frame_size, Params* params) {
  const double f = 0.9 * static_cast<double>(std::max(frame_size.width, frame_size.height));
  params->fx = f;
  params->fy = f;
  params->cx = (static_cast<double>(frame_size.width) - 1.0) * 0.5;
  params->cy = (static_cast<double>(frame_size.height) - 1.0) * 0.5;
  params->k1 = -0.25;
  params->k2 = 0.08;
  params->p1 = 0.0;
  params->p2 = 0.0;
  params->k3 = 0.0;
  params->alpha = 0.0;
}

void LoadParamsFromMat(const cv::Mat& camera_matrix, const cv::Mat& dist_coeffs, Params* params) {
  params->fx = camera_matrix.at<double>(0, 0);
  params->fy = camera_matrix.at<double>(1, 1);
  params->cx = camera_matrix.at<double>(0, 2);
  params->cy = camera_matrix.at<double>(1, 2);

  cv::Mat d = dist_coeffs.reshape(1, 1);
  d = d.clone();
  if (d.cols < 5) {
    cv::hconcat(d, cv::Mat::zeros(1, 5 - d.cols, CV_64F), d);
  }
  params->k1 = d.at<double>(0, 0);
  params->k2 = d.at<double>(0, 1);
  params->p1 = d.at<double>(0, 2);
  params->p2 = d.at<double>(0, 3);
  params->k3 = d.at<double>(0, 4);
}

cv::Mat BuildCameraMatrix(const Params& params) {
  return (cv::Mat_<double>(3, 3) << params.fx, 0.0, params.cx, 0.0, params.fy, params.cy, 0.0, 0.0, 1.0);
}

cv::Mat BuildDistCoeffs(const Params& params) {
  return (cv::Mat_<double>(1, 5) << params.k1, params.k2, params.p1, params.p2, params.k3);
}

void DrawGrid(cv::Mat* image, int step = 120) {
  const cv::Scalar color(80, 80, 80);
  for (int x = step; x < image->cols; x += step) {
    cv::line(*image, cv::Point(x, 0), cv::Point(x, image->rows - 1), color, 1);
  }
  for (int y = step; y < image->rows; y += step) {
    cv::line(*image, cv::Point(0, y), cv::Point(image->cols - 1, y), color, 1);
  }
}

void PutLabel(cv::Mat* image, const std::string& text) {
  cv::rectangle(*image, cv::Rect(8, 8, 260, 34), cv::Scalar(0, 0, 0), cv::FILLED);
  cv::putText(*image, text, cv::Point(16, 32), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2);
}

std::string FormatParams(const Params& p) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(6)
      << "fx=" << p.fx << " fy=" << p.fy << " cx=" << p.cx << " cy=" << p.cy
      << " k1=" << p.k1 << " k2=" << p.k2 << " p1=" << p.p1 << " p2=" << p.p2 << " k3=" << p.k3
      << " alpha=" << p.alpha;
  return oss.str();
}

int ToSlider(double value, double min_v, double max_v, int ticks) {
  const double clamped = std::max(min_v, std::min(max_v, value));
  const double ratio = (clamped - min_v) / (max_v - min_v);
  return static_cast<int>(std::round(ratio * ticks));
}

double FromSlider(int slider, double min_v, double max_v, int ticks) {
  const int clamped = std::max(0, std::min(ticks, slider));
  const double ratio = static_cast<double>(clamped) / static_cast<double>(ticks);
  return min_v + ratio * (max_v - min_v);
}

void SaveCurrentState(const cv::Mat& frame, const cv::Mat& undistorted, const Params& params) {
  static int save_index = 1;
  const std::string prefix = "tune_" + std::to_string(save_index);
  const std::string frame_path = prefix + "_original.png";
  const std::string undist_path = prefix + "_undistorted.png";
  const std::string yaml_path = prefix + "_camera.yaml";

  cv::imwrite(frame_path, frame);
  cv::imwrite(undist_path, undistorted);

  cv::FileStorage fs(yaml_path, cv::FileStorage::WRITE);
  fs << "camera_matrix" << BuildCameraMatrix(params);
  fs << "distortion_coefficients" << BuildDistCoeffs(params);
  fs.release();

  std::cout << "Saved snapshot:\n";
  std::cout << "  " << frame_path << '\n';
  std::cout << "  " << undist_path << '\n';
  std::cout << "  " << yaml_path << '\n';
  std::cout << "  " << FormatParams(params) << '\n';

  ++save_index;
}

}  // namespace

int main(int argc, char** argv) {
  std::cout << "OpenCV version: " << CV_VERSION << '\n';

  Options options;
  if (!ParseArgs(argc, argv, &options)) {
    return 1;
  }

  cv::VideoCapture cap(options.input_path);
  if (!cap.isOpened()) {
    std::cerr << "Failed to open video: " << options.input_path << '\n';
    return 1;
  }

  const int total_frames = std::max(1, static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT)));
  const int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
  const int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
  const cv::Size frame_size(width, height);

  std::cout << "Video: " << options.input_path << '\n';
  std::cout << "Resolution: " << width << "x" << height << ", total frames: " << total_frames << '\n';

  Params defaults;
  BuildDefaultParams(frame_size, &defaults);

  Params params = defaults;
  if (!options.camera_yaml_path.empty()) {
    cv::Mat yaml_k;
    cv::Mat yaml_d;
    if (!LoadFromYaml(options.camera_yaml_path, &yaml_k, &yaml_d)) {
      return 1;
    }
    LoadParamsFromMat(yaml_k, yaml_d, &params);
    std::cout << "Loaded initial params from YAML: " << options.camera_yaml_path << '\n';
  }

  int frame_slider = std::max(0, std::min(total_frames - 1, options.initial_frame));
  const int frame_slider_max = total_frames - 1;

  const int ticks_fx = 3000;
  const int ticks_fy = 3000;
  const int ticks_cx = 3000;
  const int ticks_cy = 3000;
  const int ticks_k = 4000;
  const int ticks_p = 4000;
  const int ticks_alpha = 1000;

  const double fx_min = frame_size.width * 0.30;
  const double fx_max = frame_size.width * 3.00;
  const double fy_min = frame_size.height * 0.30;
  const double fy_max = frame_size.height * 3.00;
  const double cx_min = -frame_size.width * 0.50;
  const double cx_max = frame_size.width * 1.50;
  const double cy_min = -frame_size.height * 0.50;
  const double cy_max = frame_size.height * 1.50;

  int slider_fx = ToSlider(params.fx, fx_min, fx_max, ticks_fx);
  int slider_fy = ToSlider(params.fy, fy_min, fy_max, ticks_fy);
  int slider_cx = ToSlider(params.cx, cx_min, cx_max, ticks_cx);
  int slider_cy = ToSlider(params.cy, cy_min, cy_max, ticks_cy);
  int slider_k1 = ToSlider(params.k1, -1.0, 1.0, ticks_k);
  int slider_k2 = ToSlider(params.k2, -1.0, 1.0, ticks_k);
  int slider_p1 = ToSlider(params.p1, -0.2, 0.2, ticks_p);
  int slider_p2 = ToSlider(params.p2, -0.2, 0.2, ticks_p);
  int slider_k3 = ToSlider(params.k3, -1.0, 1.0, ticks_k);
  int slider_alpha = ToSlider(params.alpha, 0.0, 1.0, ticks_alpha);

  const std::string window_name = "Undistort Tuner";
  cv::namedWindow(window_name, cv::WINDOW_NORMAL);
  cv::resizeWindow(window_name, 1600, 900);

  cv::createTrackbar("frame", window_name, &frame_slider, frame_slider_max);
  cv::createTrackbar("fx", window_name, &slider_fx, ticks_fx);
  cv::createTrackbar("fy", window_name, &slider_fy, ticks_fy);
  cv::createTrackbar("cx", window_name, &slider_cx, ticks_cx);
  cv::createTrackbar("cy", window_name, &slider_cy, ticks_cy);
  cv::createTrackbar("k1", window_name, &slider_k1, ticks_k);
  cv::createTrackbar("k2", window_name, &slider_k2, ticks_k);
  cv::createTrackbar("p1", window_name, &slider_p1, ticks_p);
  cv::createTrackbar("p2", window_name, &slider_p2, ticks_p);
  cv::createTrackbar("k3", window_name, &slider_k3, ticks_k);
  cv::createTrackbar("alpha", window_name, &slider_alpha, ticks_alpha);

  int last_frame_idx = -1;
  std::string last_param_signature;
  cv::Mat frame;
  cv::Mat undistorted;

  for (;;) {
    const int frame_idx = cv::getTrackbarPos("frame", window_name);
    slider_fx = cv::getTrackbarPos("fx", window_name);
    slider_fy = cv::getTrackbarPos("fy", window_name);
    slider_cx = cv::getTrackbarPos("cx", window_name);
    slider_cy = cv::getTrackbarPos("cy", window_name);
    slider_k1 = cv::getTrackbarPos("k1", window_name);
    slider_k2 = cv::getTrackbarPos("k2", window_name);
    slider_p1 = cv::getTrackbarPos("p1", window_name);
    slider_p2 = cv::getTrackbarPos("p2", window_name);
    slider_k3 = cv::getTrackbarPos("k3", window_name);
    slider_alpha = cv::getTrackbarPos("alpha", window_name);

    params.fx = FromSlider(slider_fx, fx_min, fx_max, ticks_fx);
    params.fy = FromSlider(slider_fy, fy_min, fy_max, ticks_fy);
    params.cx = FromSlider(slider_cx, cx_min, cx_max, ticks_cx);
    params.cy = FromSlider(slider_cy, cy_min, cy_max, ticks_cy);
    params.k1 = FromSlider(slider_k1, -1.0, 1.0, ticks_k);
    params.k2 = FromSlider(slider_k2, -1.0, 1.0, ticks_k);
    params.p1 = FromSlider(slider_p1, -0.2, 0.2, ticks_p);
    params.p2 = FromSlider(slider_p2, -0.2, 0.2, ticks_p);
    params.k3 = FromSlider(slider_k3, -1.0, 1.0, ticks_k);
    params.alpha = FromSlider(slider_alpha, 0.0, 1.0, ticks_alpha);

    const std::string signature = FormatParams(params);
    const bool needs_refresh = (frame_idx != last_frame_idx) || (signature != last_param_signature);

    if (needs_refresh) {
      cap.set(cv::CAP_PROP_POS_FRAMES, frame_idx);
      if (!cap.read(frame) || frame.empty()) {
        std::cerr << "Failed to read frame index " << frame_idx << '\n';
        break;
      }

      const cv::Mat camera_matrix = BuildCameraMatrix(params);
      const cv::Mat dist_coeffs = BuildDistCoeffs(params);
      const cv::Mat new_camera_matrix =
          cv::getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, frame_size, params.alpha, frame_size);

      cv::undistort(frame, undistorted, camera_matrix, dist_coeffs, new_camera_matrix);

      cv::Mat original_view = frame.clone();
      cv::Mat undist_view = undistorted.clone();
      DrawGrid(&original_view);
      DrawGrid(&undist_view);
      PutLabel(&original_view, "Original");
      PutLabel(&undist_view, "Undistorted");

      cv::Mat frame_gray;
      cv::Mat undist_gray;
      cv::cvtColor(frame, frame_gray, cv::COLOR_BGR2GRAY);
      cv::cvtColor(undistorted, undist_gray, cv::COLOR_BGR2GRAY);

      cv::Mat original_edge;
      cv::Mat undist_edge;
      cv::Canny(frame_gray, original_edge, 120, 240);
      cv::Canny(undist_gray, undist_edge, 120, 240);
      cv::cvtColor(original_edge, original_edge, cv::COLOR_GRAY2BGR);
      cv::cvtColor(undist_edge, undist_edge, cv::COLOR_GRAY2BGR);
      PutLabel(&original_edge, "Original Edge");
      PutLabel(&undist_edge, "Undistorted Edge");

      cv::Mat top;
      cv::Mat bottom;
      cv::Mat board;
      cv::hconcat(original_view, undist_view, top);
      cv::hconcat(original_edge, undist_edge, bottom);
      cv::vconcat(top, bottom, board);

      const std::string overlay1 = "Frame: " + std::to_string(frame_idx) + "/" + std::to_string(total_frames - 1);
      cv::putText(board, overlay1, cv::Point(20, board.rows - 70), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 255), 2);
      cv::putText(board, signature, cv::Point(20, board.rows - 30), cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 255, 255), 1);

      cv::imshow(window_name, board);

      last_frame_idx = frame_idx;
      last_param_signature = signature;
    }

    const int key = cv::waitKey(20);
    if (key == 27 || key == 'q' || key == 'Q') {
      break;
    }
    if (key == '[' || key == ',') {
      frame_slider = std::max(0, frame_idx - 1);
      cv::setTrackbarPos("frame", window_name, frame_slider);
    } else if (key == ']' || key == '.') {
      frame_slider = std::min(frame_slider_max, frame_idx + 1);
      cv::setTrackbarPos("frame", window_name, frame_slider);
    } else if (key == 'r' || key == 'R') {
      slider_fx = ToSlider(defaults.fx, fx_min, fx_max, ticks_fx);
      slider_fy = ToSlider(defaults.fy, fy_min, fy_max, ticks_fy);
      slider_cx = ToSlider(defaults.cx, cx_min, cx_max, ticks_cx);
      slider_cy = ToSlider(defaults.cy, cy_min, cy_max, ticks_cy);
      slider_k1 = ToSlider(defaults.k1, -1.0, 1.0, ticks_k);
      slider_k2 = ToSlider(defaults.k2, -1.0, 1.0, ticks_k);
      slider_p1 = ToSlider(defaults.p1, -0.2, 0.2, ticks_p);
      slider_p2 = ToSlider(defaults.p2, -0.2, 0.2, ticks_p);
      slider_k3 = ToSlider(defaults.k3, -1.0, 1.0, ticks_k);
      slider_alpha = ToSlider(defaults.alpha, 0.0, 1.0, ticks_alpha);

      cv::setTrackbarPos("fx", window_name, slider_fx);
      cv::setTrackbarPos("fy", window_name, slider_fy);
      cv::setTrackbarPos("cx", window_name, slider_cx);
      cv::setTrackbarPos("cy", window_name, slider_cy);
      cv::setTrackbarPos("k1", window_name, slider_k1);
      cv::setTrackbarPos("k2", window_name, slider_k2);
      cv::setTrackbarPos("p1", window_name, slider_p1);
      cv::setTrackbarPos("p2", window_name, slider_p2);
      cv::setTrackbarPos("k3", window_name, slider_k3);
      cv::setTrackbarPos("alpha", window_name, slider_alpha);
    } else if (key == 's' || key == 'S') {
      if (!frame.empty() && !undistorted.empty()) {
        SaveCurrentState(frame, undistorted, params);
      }
    }
  }

  std::cout << "Final params:\n";
  std::cout << "  " << FormatParams(params) << '\n';
  std::cout << "Apply to video command:\n";
  std::cout << "  ./build/opencv_undistort_video --input \"" << options.input_path << "\" "
            << "--fx " << params.fx << " --fy " << params.fy << " --cx " << params.cx << " --cy " << params.cy << " "
            << "--k1 " << params.k1 << " --k2 " << params.k2 << " --p1 " << params.p1 << " --p2 " << params.p2 << " --k3 " << params.k3
            << " --alpha " << params.alpha << " --output tuned_output.mp4\n";

  return 0;
}
