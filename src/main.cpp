#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <chrono>
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

static const std::vector<std::string> kCocoNames = {
    "person","bicycle","car","motorcycle","airplane","bus","train","truck"
};

struct SmoothLane {
    bool valid = false;
    double slope = 0.0;
    double intercept = 0.0;
};

void drawLanesAndCorridor(cv::Mat& frame, SmoothLane& leftL, SmoothLane& rightL) {
    cv::Mat hls, whiteMask, yellowMask, colorMask, gray, blur, edges, combined;
    cv::cvtColor(frame, hls, cv::COLOR_BGR2HLS);
    cv::inRange(hls, cv::Scalar(0, 155, 0), cv::Scalar(180, 255, 255), whiteMask);
    cv::inRange(hls, cv::Scalar(12, 60, 65), cv::Scalar(38, 235, 255), yellowMask);
    cv::bitwise_or(whiteMask, yellowMask, colorMask);
    cv::dilate(colorMask, colorMask, cv::Mat(), cv::Point(-1, -1), 2);

    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, blur, cv::Size(5, 5), 0);
    cv::Canny(blur, edges, 35, 110);
    cv::bitwise_and(edges, colorMask, combined);

    int h = frame.rows, w = frame.cols;
    cv::Mat mask = cv::Mat::zeros(combined.size(), CV_8UC1);
    std::vector<cv::Point> roi = {
        cv::Point(static_cast<int>(w * 0.14), h),
        cv::Point(static_cast<int>(w * 0.40), static_cast<int>(h * 0.60)),
        cv::Point(static_cast<int>(w * 0.60), static_cast<int>(h * 0.60)),
        cv::Point(static_cast<int>(w * 0.88), h)
    };
    cv::fillConvexPoly(mask, roi, cv::Scalar(255));
    cv::Mat masked;
    cv::bitwise_and(combined, mask, masked);

    std::vector<cv::Vec4i> lines;
    cv::HoughLinesP(masked, lines, 2, 3.1415926535 / 180.0, 18, 15, 130);

    double lSlopeSum = 0, lIntSum = 0, lWeightSum = 0;
    double rSlopeSum = 0, rIntSum = 0, rWeightSum = 0;
    double yTopCheck = h * 0.66;

    for (const auto& l : lines) {
        double dx = static_cast<double>(l[2] - l[0]);
        double dy = static_cast<double>(l[3] - l[1]);
        if (std::abs(dx) < 1e-3) continue;
        double slope = dy / dx;
        double intercept = l[1] - slope * l[0];
        double xBot = (h - intercept) / slope;
        double xTop = (yTopCheck - intercept) / slope;
        double weight = std::hypot(dx, dy);

        if (slope < -0.45 && slope > -1.25 && xBot > w * 0.15 && xBot < w * 0.48 && xTop > w * 0.34 && xTop < w * 0.50) {
            lSlopeSum += slope * weight; lIntSum += intercept * weight; lWeightSum += weight;
        } else if (slope > 0.45 && slope < 1.25 && xBot > w * 0.52 && xBot < w * 0.88 && xTop > w * 0.50 && xTop < w * 0.66) {
            rSlopeSum += slope * weight; rIntSum += intercept * weight; rWeightSum += weight;
        }
    }

    const double alpha = 0.25;
    if (lWeightSum > 0.0) {
        double s = lSlopeSum / lWeightSum, b = lIntSum / lWeightSum;
        if (!leftL.valid) { leftL = {true, s, b}; }
        else { leftL.slope = alpha * s + (1 - alpha) * leftL.slope; leftL.intercept = alpha * b + (1 - alpha) * leftL.intercept; }
    }
    if (rWeightSum > 0.0) {
        double s = rSlopeSum / rWeightSum, b = rIntSum / rWeightSum;
        if (!rightL.valid) { rightL = {true, s, b}; }
        else { rightL.slope = alpha * s + (1 - alpha) * rightL.slope; rightL.intercept = alpha * b + (1 - alpha) * rightL.intercept; }
    }

    int y1 = h;
    int y2 = static_cast<int>(h * 0.66);
    bool haveL = leftL.valid && std::abs(leftL.slope) > 0.1;
    bool haveR = rightL.valid && std::abs(rightL.slope) > 0.1;

    int lx1 = 0, lx2 = 0, rx1 = 0, rx2 = 0;
    if (haveL) {
        lx1 = static_cast<int>((y1 - leftL.intercept) / leftL.slope);
        lx2 = static_cast<int>((y2 - leftL.intercept) / leftL.slope);
    }
    if (haveR) {
        rx1 = static_cast<int>((y1 - rightL.intercept) / rightL.slope);
        rx2 = static_cast<int>((y2 - rightL.intercept) / rightL.slope);
    }
    if (haveL && haveR) {
        if (lx2 >= rx2 - 30) {
            int mid = (lx2 + rx2) / 2;
            lx2 = mid - 20;
            rx2 = mid + 20;
        }
        cv::Point pL1(lx1, y1), pL2(lx2, y2), pR2(rx2, y2), pR1(rx1, y1);
        cv::Mat overlay = frame.clone();
        std::vector<cv::Point> poly = {pL1, pL2, pR2, pR1};
        cv::fillConvexPoly(overlay, poly, cv::Scalar(0, 180, 0));
        cv::addWeighted(overlay, 0.22, frame, 0.78, 0, frame);
    }
    if (haveL) cv::line(frame, cv::Point(lx1, y1), cv::Point(lx2, y2), cv::Scalar(0, 255, 120), 4, cv::LINE_AA);
    if (haveR) cv::line(frame, cv::Point(rx1, y1), cv::Point(rx2, y2), cv::Scalar(0, 255, 120), 4, cv::LINE_AA);
}

int main(int argc, char** argv) {
    std::string videoPath = (argc > 1) ? argv[1] : "C:/ADAS_FCW/highway_full.mp4";
    std::string outPath   = (argc > 2) ? argv[2] : "C:/ADAS_FCW/ADAS_FCW_OUTPUT.mp4";
    bool showGui          = !(argc > 3 && std::string(argv[3]) == "nogui");
    std::string modelPath = "C:/ADAS_FCW/models/yolov8n.onnx";

    cv::VideoCapture cap(videoPath);
    if (!cap.isOpened()) {
        std::cerr << "[ERROR] Cannot open video: " << videoPath << std::endl;
        return -1;
    }

    cv::dnn::Net net = cv::dnn::readNetFromONNX(modelPath);
    std::string accelMode = "RTX 3050 CUDA";
    try {
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA);
        cv::Mat dummy = cv::Mat::zeros(640, 640, CV_8UC3);
        cv::Mat blob = cv::dnn::blobFromImage(dummy, 1.0 / 255.0, cv::Size(640, 640), cv::Scalar(), true, false);
        net.setInput(blob);
        net.forward();
    } catch (const cv::Exception&) {
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        accelMode = "CPU OpenCV";
    }

    double vidFps = cap.get(cv::CAP_PROP_FPS);
    if (vidFps <= 0) vidFps = 30.0;

    int outW = 1280, outH = 720;
    cv::VideoWriter writer(outPath, cv::VideoWriter::fourcc('m','p','4','v'), vidFps, cv::Size(outW, outH));

    if (showGui) {
        cv::namedWindow("ADAS Perception & FCW (Press Q to Quit)", cv::WINDOW_NORMAL);
        cv::resizeWindow("ADAS Perception & FCW (Press Q to Quit)", 1080, 610);
    }

    SmoothLane leftL, rightL;
    cv::Mat raw, frame;
    double smoothFps = 0.0;
    double prevEgoDist = 999.0;
    int fcwHold = 0;
    double heldDist = 999.0, heldTtc = 1.0;
    int totalFrames = 0, bothLaneFrames = 0, fcwFrames = 0;

    while (cap.read(raw)) {
        totalFrames++;
        auto t0 = std::chrono::high_resolution_clock::now();
        cv::resize(raw, frame, cv::Size(outW, outH));

        drawLanesAndCorridor(frame, leftL, rightL);
        if (leftL.valid && rightL.valid) bothLaneFrames++;

        cv::Mat blob = cv::dnn::blobFromImage(frame, 1.0 / 255.0, cv::Size(640, 640), cv::Scalar(), true, false);
        net.setInput(blob);
        std::vector<cv::Mat> outputs;
        net.forward(outputs, net.getUnconnectedOutLayersNames());

        cv::Mat out;
        if (outputs[0].size[1] == 84) {
            cv::Mat tmp(outputs[0].size[1], outputs[0].size[2], CV_32F, outputs[0].ptr<float>());
            cv::transpose(tmp, out);
        } else {
            out = cv::Mat(outputs[0].size[1], outputs[0].size[2], CV_32F, outputs[0].ptr<float>());
        }

        float xScale = static_cast<float>(outW) / 640.0f;
        float yScale = static_cast<float>(outH) / 640.0f;

        std::vector<int> classIds;
        std::vector<float> confs;
        std::vector<cv::Rect> boxes;

        for (int i = 0; i < out.rows; ++i) {
            float* data = out.ptr<float>(i);
            cv::Mat scores(1, 80, CV_32F, data + 4);
            cv::Point classIdPt;
            double maxScore;
            cv::minMaxLoc(scores, nullptr, &maxScore, nullptr, &classIdPt);
            int cid = classIdPt.x;
            if (maxScore >= 0.30 && (cid == 0 || cid == 1 || cid == 2 || cid == 3 || cid == 5 || cid == 7)) {
                float cx = data[0], cy = data[1], bw = data[2], bh = data[3];
                if (cx <= 2.0f && cy <= 2.0f && bw <= 2.0f && bh <= 2.0f) {
                    cx *= 640.0f; cy *= 640.0f; bw *= 640.0f; bh *= 640.0f;
                }
                int left = static_cast<int>((cx - 0.5f * bw) * xScale);
                int top  = static_cast<int>((cy - 0.5f * bh) * yScale);
                int w    = static_cast<int>(bw * xScale);
                int h    = static_cast<int>(bh * yScale);
                boxes.emplace_back(left, top, w, h);
                confs.push_back(static_cast<float>(maxScore));
                classIds.push_back(cid);
            }
        }

        std::vector<int> indices;
        cv::dnn::NMSBoxes(boxes, confs, 0.30f, 0.45f, indices);

        bool fcwAlert = false;
        double minEgoDist = 999.0;
        double focalPx = outW * 0.48;

        for (int idx : indices) {
            cv::Rect b = boxes[idx] & cv::Rect(0, 0, outW, outH);
            if (b.width < 12 || b.height < 12) continue;

            int cid = classIds[idx];
            std::string label = (cid < static_cast<int>(kCocoNames.size())) ? kCocoNames[cid] : "vehicle";
            double realW = (cid == 5 || cid == 7) ? 2.4 : (cid == 0 || cid == 1 || cid == 3 ? 0.75 : 1.8);
            double distM = (realW * focalPx) / static_cast<double>(b.width);

            double cx = b.x + b.width * 0.5;
            double yBot = static_cast<double>(b.y + b.height);
            double xLeftBound = outW * 0.38;
            double xRightBound = outW * 0.62;
            if (leftL.valid && rightL.valid && std::abs(leftL.slope) > 0.1 && std::abs(rightL.slope) > 0.1) {
                double xl = (yBot - leftL.intercept) / leftL.slope;
                double xr = (yBot - rightL.intercept) / rightL.slope;
                if (xl < xr - 20.0) {
                    xLeftBound = xl + 5.0;
                    xRightBound = xr - 5.0;
                }
            }
            bool inEgoLane = (cx >= xLeftBound && cx <= xRightBound) && (yBot > outH * 0.45);

            cv::Scalar color(0, 255, 0);
            std::string tag = "";
            if (inEgoLane && distM < 34.0) {
                color = cv::Scalar(0, 0, 255);
                fcwAlert = true;
                minEgoDist = std::min(minEgoDist, distM);
            } else if (inEgoLane && distM < 45.0) {
                color = cv::Scalar(0, 165, 255);
            } else if (!inEgoLane && distM < 18.0) {
                color = cv::Scalar(255, 220, 0);
                tag = " [ADJ]";
            }

            cv::rectangle(frame, b, color, 2);
            std::ostringstream ss;
            ss << label << " " << std::fixed << std::setprecision(1) << distM << "m" << tag;
            int baseLine = 0;
            cv::Size tSz = cv::getTextSize(ss.str(), cv::FONT_HERSHEY_SIMPLEX, 0.55, 2, &baseLine);
            cv::rectangle(frame, cv::Point(b.x, std::max(0, b.y - tSz.height - 8)),
                          cv::Point(b.x + tSz.width + 6, std::max(0, b.y)), color, cv::FILLED);
            cv::putText(frame, ss.str(), cv::Point(b.x + 3, std::max(14, b.y - 4)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 0, 0), 2);
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        double fps = (dt > 0) ? (1.0 / dt) : 0.0;
        smoothFps = (smoothFps == 0.0) ? fps : (0.15 * fps + 0.85 * smoothFps);

        cv::Mat hud = frame.clone();
        cv::rectangle(hud, cv::Point(0, 0), cv::Point(outW, 48), cv::Scalar(15, 15, 20), cv::FILLED);
        cv::addWeighted(hud, 0.78, frame, 0.22, 0, frame);

        std::ostringstream hudTxt;
        hudTxt << "ADAS PERCEPTION | YOLOv8n + HLS/CANNY LANE + FCW | " << accelMode
               << " | FPS: " << std::fixed << std::setprecision(1) << smoothFps
               << " | Objects: " << indices.size();
        cv::putText(frame, hudTxt.str(), cv::Point(35, 31),
                    cv::FONT_HERSHEY_SIMPLEX, 0.58, cv::Scalar(0, 255, 220), 2);

        if (fcwAlert) {
            fcwHold = 45;
            heldDist = minEgoDist;
            double relV = (prevEgoDist < 500.0 && dt > 0.0) ? (prevEgoDist - minEgoDist) / dt : 0.0;
            heldTtc = (relV > 0.5) ? std::clamp(minEgoDist / relV, 0.3, 9.9) : std::clamp(minEgoDist / 10.0, 0.5, 4.5);
        }
        if (fcwHold > 0) {
            fcwHold--;
            fcwFrames++;
            std::ostringstream warn;
            warn << "!! COLLISION WARNING | DIST: " << std::fixed << std::setprecision(1) << heldDist << "m | TTC: " << heldTtc << "s !!";
            cv::rectangle(frame, cv::Point(outW / 2 - 360, 60), cv::Point(outW / 2 + 360, 108), cv::Scalar(0, 0, 220), cv::FILLED);
            cv::putText(frame, warn.str(), cv::Point(outW / 2 - 340, 92),
                        cv::FONT_HERSHEY_SIMPLEX, 0.72, cv::Scalar(255, 255, 255), 2);
        }
        prevEgoDist = minEgoDist;

        writer.write(frame);
        if (showGui) {
            cv::imshow("ADAS Perception & FCW (Press Q to Quit)", frame);
            int key = cv::waitKey(1);
            if (key == 'q' || key == 'Q' || key == 27) break;
        }
    }

    std::cout << "[STATS] Frames=" << totalFrames << " | BothLanes=" << bothLaneFrames << " | EgoFCW=" << fcwFrames << std::endl;
    writer.release();
    cap.release();
    if (showGui) cv::destroyAllWindows();
    return 0;
}
