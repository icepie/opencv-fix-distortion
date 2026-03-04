#include <iostream>
#include <limits>
#include <string>

#include <opencv2/opencv.hpp>

namespace {

struct Options {
  std::string input_path;
  std::string output_path = "output_undistorted_video.mp4";
  std::string compare_output_path;
  std::string camera_yaml_path;
  double alpha = 0.0;
  int start_frame = 0;
  int max_frames = 0;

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
      << "  opencv_undistort_video --input <video_path> [options]\n\n"
      << "Options:\n"
      << "  --output <path>       Output video path (default: output_undistorted_video.mp4)\n"
      << "  --compare-output <path>  Save side-by-side comparison video\n"
      << "  --camera <yaml>       Camera YAML (camera_matrix + distortion_coefficients)\n"
      << "  --alpha <0..1>        Crop level for getOptimalNewCameraMatrix (default: 0)\n"
      << "  --start-frame <n>     Start processing from frame n (default: 0)\n"
      << "  --max-frames <n>      Process at most n frames (0 means all)\n"
      << "  --fx --fy --cx --cy   Camera intrinsics\n"
      << "  --k1 --k2 --p1 --p2 --k3  Distortion coefficients\n"
      << "  --help                Show this help\n\n"
      << "Priority:\n"
      << "  CLI intrinsics/distortion > YAML camera file > built-in demo values\n";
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
    }
    if (arg == "--input") {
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
    } else if (arg == "--compare-output") {
      if (!ReadNextValue(argc, argv, &i, &value)) {
        std::cerr << "Missing value for --compare-output\n";
        return false;
      }
      options->compare_output_path = value;
    } else if (arg == "--camera") {
      if (!ReadNextValue(argc, argv, &i, &value)) {
        std::cerr << "Missing value for --camera\n";
        return false;
      }
      options->camera_yaml_path = value;
    } else if (arg == "--alpha") {
      if (!ReadNextValue(argc, argv, &i, &value) || !ParseDouble(value, &options->alpha)) {
        std::cerr << "Invalid value for --alpha\n";
        return false;
      }
      if (options->alpha < 0.0 || options->alpha > 1.0) {
        std::cerr << "--alpha must be in [0, 1]\n";
        return false;
      }
    } else if (arg == "--start-frame") {
      if (!ReadNextValue(argc, argv, &i, &value) || !ParseInt(value, &options->start_frame)) {
        std::cerr << "Invalid value for --start-frame\n";
        return false;
      }
      if (options->start_frame < 0) {
        std::cerr << "--start-frame must be >= 0\n";
        return false;
      }
    } else if (arg == "--max-frames") {
      if (!ReadNextValue(argc, argv, &i, &value) || !ParseInt(value, &options->max_frames)) {
        std::cerr << "Invalid value for --max-frames\n";
        return false;
      }
      if (options->max_frames < 0) {
        std::cerr << "--max-frames must be >= 0\n";
        return false;
      }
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
    std::cerr << "YAML missing camera_matrix/distortion_coefficients.\n";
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

void BuildDefaultParams(const cv::Size& frame_size, cv::Mat* camera_matrix, cv::Mat* dist_coeffs) {
  const double f = 0.9 * static_cast<double>(std::max(frame_size.width, frame_size.height));
  const double cx = (static_cast<double>(frame_size.width) - 1.0) * 0.5;
  const double cy = (static_cast<double>(frame_size.height) - 1.0) * 0.5;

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

  cv::VideoCapture cap(options.input_path);
  if (!cap.isOpened()) {
    std::cerr << "Failed to open input video: " << options.input_path << '\n';
    return 1;
  }

  const int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
  const int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
  double fps = cap.get(cv::CAP_PROP_FPS);
  if (fps <= 0.0) {
    fps = 30.0;
  }
  const int frame_count = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));
  const cv::Size frame_size(width, height);

  std::cout << "Input video: " << options.input_path << '\n';
  std::cout << "Resolution: " << width << "x" << height << ", FPS: " << fps << ", frames: " << frame_count << '\n';

  if (options.start_frame > 0) {
    if (frame_count > 0 && options.start_frame >= frame_count) {
      std::cerr << "--start-frame exceeds video frame count\n";
      return 1;
    }
    cap.set(cv::CAP_PROP_POS_FRAMES, options.start_frame);
  }

  cv::Mat camera_matrix;
  cv::Mat dist_coeffs;
  if (HasCliIntrinsics(options)) {
    BuildCliParams(options, &camera_matrix, &dist_coeffs);
    std::cout << "Using camera params from CLI.\n";
  } else if (!options.camera_yaml_path.empty()) {
    if (!LoadFromYaml(options.camera_yaml_path, &camera_matrix, &dist_coeffs)) {
      return 1;
    }
    std::cout << "Using camera params from YAML: " << options.camera_yaml_path << '\n';
  } else {
    BuildDefaultParams(frame_size, &camera_matrix, &dist_coeffs);
    std::cout << "Using built-in demo camera params.\n";
  }

  std::cout << "camera_matrix:\n" << camera_matrix << '\n';
  std::cout << "dist_coeffs: " << dist_coeffs.reshape(1, 1) << '\n';

  const cv::Mat new_camera_matrix =
      cv::getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, frame_size, options.alpha, frame_size);

  cv::Mat map1;
  cv::Mat map2;
  cv::initUndistortRectifyMap(
      camera_matrix,
      dist_coeffs,
      cv::Mat(),
      new_camera_matrix,
      frame_size,
      CV_16SC2,
      map1,
      map2
  );

  int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
  cv::VideoWriter writer(options.output_path, fourcc, fps, frame_size);
  if (!writer.isOpened()) {
    fourcc = cv::VideoWriter::fourcc('a', 'v', 'c', '1');
    writer.open(options.output_path, fourcc, fps, frame_size);
  }
  if (!writer.isOpened()) {
    std::cerr << "Failed to open output video for writing: " << options.output_path << '\n';
    return 1;
  }

  cv::VideoWriter compare_writer;
  if (!options.compare_output_path.empty()) {
    int compare_fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
    compare_writer.open(options.compare_output_path, compare_fourcc, fps, cv::Size(frame_size.width * 2, frame_size.height));
    if (!compare_writer.isOpened()) {
      compare_fourcc = cv::VideoWriter::fourcc('a', 'v', 'c', '1');
      compare_writer.open(options.compare_output_path, compare_fourcc, fps, cv::Size(frame_size.width * 2, frame_size.height));
    }
    if (!compare_writer.isOpened()) {
      std::cerr << "Failed to open compare video for writing: " << options.compare_output_path << '\n';
      return 1;
    }
  }

  cv::Mat frame;
  cv::Mat undistorted;
  cv::Mat frame_with_label;
  cv::Mat undistorted_with_label;
  cv::Mat compare_frame;
  int processed_frames = 0;
  while (cap.read(frame)) {
    if (options.max_frames > 0 && processed_frames >= options.max_frames) {
      break;
    }

    cv::remap(frame, undistorted, map1, map2, cv::INTER_LINEAR);
    writer.write(undistorted);

    if (compare_writer.isOpened()) {
      frame_with_label = frame.clone();
      undistorted_with_label = undistorted.clone();
      cv::putText(frame_with_label, "Original", cv::Point(20, 40), cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 0), 2);
      cv::putText(undistorted_with_label, "Undistorted", cv::Point(20, 40), cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 0), 2);
      cv::hconcat(frame_with_label, undistorted_with_label, compare_frame);
      compare_writer.write(compare_frame);
    }

    ++processed_frames;
    if (processed_frames % 200 == 0) {
      std::cout << "Processed " << processed_frames << " frames...\n";
    }
  }

  writer.release();
  if (compare_writer.isOpened()) {
    compare_writer.release();
  }
  cap.release();

  std::cout << "Done. Processed frames: " << processed_frames << '\n';
  std::cout << "Start frame: " << options.start_frame << '\n';
  std::cout << "Saved output video: " << options.output_path << '\n';
  if (!options.compare_output_path.empty()) {
    std::cout << "Saved compare video: " << options.compare_output_path << '\n';
  }
  return 0;
}
