#include <iostream>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

namespace {

struct Options {
  std::string input_path;
  std::string output_path = "output_undistorted.png";
  std::string preview_path = "output_undistort_preview.png";
  std::string camera_yaml_path;

  bool has_fx = false;
  bool has_fy = false;
  bool has_cx = false;
  bool has_cy = false;

  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  double k1 = 0.0;
  double k2 = 0.0;
  double p1 = 0.0;
  double p2 = 0.0;
  double k3 = 0.0;
};

void PrintUsage() {
  std::cout
      << "Usage:\n"
      << "  opencv_undistort_demo --input <image_path> [options]\n\n"
      << "Options:\n"
      << "  --output <path>       Output undistorted image path\n"
      << "  --preview <path>      Output side-by-side preview path\n"
      << "  --camera <yaml>       Read camera params from YAML\n"
      << "  --fx --fy --cx --cy   Camera intrinsics\n"
      << "  --k1 --k2 --p1 --p2 --k3  Distortion coefficients\n"
      << "  --help                Show this help\n\n"
      << "Priority:\n"
      << "  CLI intrinsics/distortion > YAML camera file > built-in demo values\n\n"
      << "Examples:\n"
      << "  ./build/opencv_undistort_demo --input input.jpg\n"
      << "  ./build/opencv_undistort_demo --input input.jpg --camera camera_params_example.yaml\n"
      << "  ./build/opencv_undistort_demo --input input.jpg --fx 900 --fy 900 --cx 640 --cy 360 --k1 -0.23 --k2 0.07\n";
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
    } else if (arg == "--output") {
      if (!ReadNextValue(argc, argv, &i, &value)) {
        std::cerr << "Missing value for --output\n";
        return false;
      }
      options->output_path = value;
    } else if (arg == "--preview") {
      if (!ReadNextValue(argc, argv, &i, &value)) {
        std::cerr << "Missing value for --preview\n";
        return false;
      }
      options->preview_path = value;
    } else if (arg == "--camera") {
      if (!ReadNextValue(argc, argv, &i, &value)) {
        std::cerr << "Missing value for --camera\n";
        return false;
      }
      options->camera_yaml_path = value;
    } else if (arg == "--fx") {
      if (!ReadNextValue(argc, argv, &i, &value) || !ParseDouble(value, &options->fx)) {
        std::cerr << "Invalid value for --fx\n";
        return false;
      }
      options->has_fx = true;
    } else if (arg == "--fy") {
      if (!ReadNextValue(argc, argv, &i, &value) || !ParseDouble(value, &options->fy)) {
        std::cerr << "Invalid value for --fy\n";
        return false;
      }
      options->has_fy = true;
    } else if (arg == "--cx") {
      if (!ReadNextValue(argc, argv, &i, &value) || !ParseDouble(value, &options->cx)) {
        std::cerr << "Invalid value for --cx\n";
        return false;
      }
      options->has_cx = true;
    } else if (arg == "--cy") {
      if (!ReadNextValue(argc, argv, &i, &value) || !ParseDouble(value, &options->cy)) {
        std::cerr << "Invalid value for --cy\n";
        return false;
      }
      options->has_cy = true;
    } else if (arg == "--k1") {
      if (!ReadNextValue(argc, argv, &i, &value) || !ParseDouble(value, &options->k1)) {
        std::cerr << "Invalid value for --k1\n";
        return false;
      }
    } else if (arg == "--k2") {
      if (!ReadNextValue(argc, argv, &i, &value) || !ParseDouble(value, &options->k2)) {
        std::cerr << "Invalid value for --k2\n";
        return false;
      }
    } else if (arg == "--p1") {
      if (!ReadNextValue(argc, argv, &i, &value) || !ParseDouble(value, &options->p1)) {
        std::cerr << "Invalid value for --p1\n";
        return false;
      }
    } else if (arg == "--p2") {
      if (!ReadNextValue(argc, argv, &i, &value) || !ParseDouble(value, &options->p2)) {
        std::cerr << "Invalid value for --p2\n";
        return false;
      }
    } else if (arg == "--k3") {
      if (!ReadNextValue(argc, argv, &i, &value) || !ParseDouble(value, &options->k3)) {
        std::cerr << "Invalid value for --k3\n";
        return false;
      }
    } else {
      std::cerr << "Unknown argument: " << arg << '\n';
      return false;
    }
  }

  if (options->input_path.empty()) {
    std::cerr << "--input is required\n";
    return false;
  }

  const int intrinsics_flags_count =
      static_cast<int>(options->has_fx) + static_cast<int>(options->has_fy) +
      static_cast<int>(options->has_cx) + static_cast<int>(options->has_cy);
  if (intrinsics_flags_count > 0 && intrinsics_flags_count < 4) {
    std::cerr << "If one of --fx/--fy/--cx/--cy is set, all four must be set\n";
    return false;
  }

  return true;
}

bool HasCliIntrinsics(const Options& options) {
  return options.has_fx && options.has_fy && options.has_cx && options.has_cy;
}

bool LoadFromYaml(const std::string& yaml_path, cv::Mat* camera_matrix, cv::Mat* dist_coeffs) {
  cv::FileStorage fs(yaml_path, cv::FileStorage::READ);
  if (!fs.isOpened()) {
    std::cerr << "Cannot open camera YAML: " << yaml_path << '\n';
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
    std::cerr << "YAML missing required fields. Need camera_matrix and distortion_coefficients.\n";
    return false;
  }

  if (camera_matrix->rows != 3 || camera_matrix->cols != 3) {
    std::cerr << "camera_matrix must be 3x3\n";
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

void BuildDefaultParams(const cv::Size& image_size, cv::Mat* camera_matrix, cv::Mat* dist_coeffs) {
  const double f = 0.9 * static_cast<double>(std::max(image_size.width, image_size.height));
  const double cx = (static_cast<double>(image_size.width) - 1.0) * 0.5;
  const double cy = (static_cast<double>(image_size.height) - 1.0) * 0.5;

  *camera_matrix = (cv::Mat_<double>(3, 3) << f, 0.0, cx, 0.0, f, cy, 0.0, 0.0, 1.0);
  *dist_coeffs = (cv::Mat_<double>(1, 5) << -0.25, 0.08, 0.0, 0.0, 0.0);
}

void BuildCliParams(const Options& options, cv::Mat* camera_matrix, cv::Mat* dist_coeffs) {
  *camera_matrix = (cv::Mat_<double>(3, 3) << options.fx, 0.0, options.cx, 0.0, options.fy, options.cy, 0.0, 0.0, 1.0);
  *dist_coeffs = (cv::Mat_<double>(1, 5) << options.k1, options.k2, options.p1, options.p2, options.k3);
}

}  // namespace

int main(int argc, char** argv) {
  std::cout << "OpenCV version: " << CV_VERSION << '\n';

  Options options;
  if (!ParseArgs(argc, argv, &options)) {
    return 1;
  }

  const cv::Mat image = cv::imread(options.input_path, cv::IMREAD_COLOR);
  if (image.empty()) {
    std::cerr << "Failed to read input image: " << options.input_path << '\n';
    return 1;
  }

  cv::Mat camera_matrix;
  cv::Mat dist_coeffs;

  const bool has_cli_intrinsics = HasCliIntrinsics(options);
  if (has_cli_intrinsics) {
    BuildCliParams(options, &camera_matrix, &dist_coeffs);
    std::cout << "Using camera params from CLI.\n";
  } else if (!options.camera_yaml_path.empty()) {
    if (!LoadFromYaml(options.camera_yaml_path, &camera_matrix, &dist_coeffs)) {
      return 1;
    }
    std::cout << "Using camera params from YAML: " << options.camera_yaml_path << '\n';
  } else {
    BuildDefaultParams(image.size(), &camera_matrix, &dist_coeffs);
    std::cout << "Using built-in demo camera params.\n";
  }

  const cv::Mat dist_row = dist_coeffs.reshape(1, 1);
  std::cout << "camera_matrix:\n" << camera_matrix << '\n';
  std::cout << "dist_coeffs: " << dist_row << '\n';

  cv::Mat undistorted;
  const cv::Mat optimal_camera_matrix =
      cv::getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, image.size(), 1.0, image.size());
  cv::undistort(image, undistorted, camera_matrix, dist_coeffs, optimal_camera_matrix);

  if (undistorted.empty()) {
    std::cerr << "Undistort failed.\n";
    return 1;
  }

  cv::Mat preview;
  cv::hconcat(image, undistorted, preview);
  cv::putText(preview, "Original", cv::Point(20, 40), cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 0), 2);
  cv::putText(
      preview,
      "Undistorted",
      cv::Point(image.cols + 20, 40),
      cv::FONT_HERSHEY_SIMPLEX,
      1.0,
      cv::Scalar(0, 255, 0),
      2
  );

  const bool ok_output = cv::imwrite(options.output_path, undistorted);
  const bool ok_preview = cv::imwrite(options.preview_path, preview);
  if (!ok_output || !ok_preview) {
    std::cerr << "Failed to save output images.\n";
    return 1;
  }

  std::cout << "Saved: " << options.output_path << '\n';
  std::cout << "Saved: " << options.preview_path << '\n';
  return 0;
}
