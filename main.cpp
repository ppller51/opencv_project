#include <opencv2/opencv.hpp>
#include <vector>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <filesystem>
#include <iomanip>

namespace fs = std::filesystem;
using namespace cv;
using namespace std;

bool sortByRectX(const pair<Rect, double>& a, const pair<Rect, double>& b) {
    return a.first.x < b.first.x;
}

double calculateCenterDistance(const Rect& rect1, const Rect& rect2) {
    Point2f c1(rect1.x + rect1.width/2.0f, rect1.y + rect1.height/2.0f);
    Point2f c2(rect2.x + rect2.width/2.0f, rect2.y + rect2.height/2.0f);
    return sqrt(pow(c2.x - c1.x, 2) + pow(c2.y - c1.y, 2));
}

vector<pair<Rect, double>> filterByDistance(const vector<pair<Rect, double>>& input_contours, double max_dist = 100.0) {
    vector<pair<Rect, double>> distance_filtered;
    int n = input_contours.size();
    if (n == 0) return distance_filtered;

    vector<bool> is_valid(n, false);
    if (n == 1) {
        is_valid[0] = true;
    } else {
        for (int i = 0; i < n - 1; i++) {
            double dist = calculateCenterDistance(input_contours[i].first, input_contours[i+1].first);
            if (dist < max_dist) {
                is_valid[i] = true;
                is_valid[i+1] = true;
            }
        }
    }

    for (int i = 0; i < n; i++) {
        if (is_valid[i]) {
            distance_filtered.emplace_back(input_contours[i].first, input_contours[i].second);
        }
    }
    return distance_filtered;
}

vector<pair<Rect, double>> filterByContinuousRule(const vector<pair<Rect, double>>& input_contours) {
    vector<pair<Rect, double>> rule_filtered;
    int n = input_contours.size();
    if (n < 3) return rule_filtered;

    vector<bool> is_valid(n, false);
    for (int i = 0; i <= n - 3; i++) {
        double area_left = input_contours[i].second;
        double area_mid = input_contours[i+1].second;
        double area_right = input_contours[i+2].second;
        if (area_mid > area_left && area_mid > area_right) {
            is_valid[i] = true;
            is_valid[i+1] = true;
            is_valid[i+2] = true;
        }
    }

    for (int i = 0; i < n; i++) {
        if (is_valid[i]) {
            rule_filtered.emplace_back(input_contours[i].first, input_contours[i].second);
        }
    }
    return rule_filtered;
}

//提取最大面积绿色框内内容并单独保存 
Mat extractMaxAreaBoxContent(const Mat& originalImg, const vector<pair<Rect, double>>& final_ok, const string& savePath) {
    double maxArea = 0.0;
    Rect maxAreaRect;
    for (const auto& pair : final_ok) {
        if (pair.second > maxArea) {
            maxArea = pair.second;
            maxAreaRect = pair.first;
        }
    }

    Mat maxBoxContent = originalImg(maxAreaRect).clone();
    if (maxBoxContent.empty()) {
        cerr << "错误：无法提取最大面积方框内内容（ROI为空）！" << endl;
        return Mat();
    }

    if (imwrite(savePath, maxBoxContent)) {
        cout << "\n已单独保存最大面积绿色框内内容 → " << fs::path(savePath).filename() << endl;
        cout << "   裁剪区域位置：(x:" << maxAreaRect.x << ", y:" << maxAreaRect.y 
             << ")，尺寸：" << maxAreaRect.width << "x" << maxAreaRect.height << endl;
    } else {
        cerr << "错误：无法保存最大面积方框内内容！" << endl;
    }

    return maxBoxContent;
}

// 输出匹配度最高的数字
string getBestMatchDigit(const Mat& maxBoxContent, const string& modelDir) {

    vector<pair<int, double>> digitMatchScores;
    for (int digit = 0; digit < 10; digit++) {
        fs::path templatePath = modelDir + "/" + to_string(digit) + ".png";
        Mat templateImg = imread(templatePath.string());
        double matchScore = 0.0;

        if (!templateImg.empty()) {

            Mat targetGray, templateGray;
            cvtColor(maxBoxContent, targetGray, COLOR_BGR2GRAY);
            cvtColor(templateImg, templateGray, COLOR_BGR2GRAY);

            Mat targetBinary, templateBinary;
            int thresh = (digit == 4) ? 100 : 120; 
            threshold(targetGray, targetBinary, 120, 255, THRESH_BINARY_INV);
            threshold(templateGray, templateBinary, thresh, 255, THRESH_BINARY_INV);

            Mat kernel = getStructuringElement(MORPH_RECT, Size(2, 2));
            if (digit == 4) {
                morphologyEx(templateBinary, templateBinary, MORPH_DILATE, kernel, Point(-1, -1), 1);
            }
            morphologyEx(targetBinary, targetBinary, MORPH_DILATE, kernel, Point(-1, -1), 1);

            Mat resizedTemplate;
            resize(templateBinary, resizedTemplate, targetBinary.size());
            Mat matchResult;
            matchTemplate(targetBinary, resizedTemplate, matchResult, TM_CCOEFF_NORMED);

            double minVal, maxVal;
            minMaxLoc(matchResult, &minVal, &maxVal, nullptr, nullptr);
            matchScore = (maxVal + 1.0) / 2.0;

            //匹配度>0.5时加0.05
            if (digit == 4 && matchScore > 0.5) {
                matchScore = min(1.0, matchScore + 0.05);
            }
        } else {
            cerr << "警告：数字 " << digit << " 的模板缺失,匹配度设为0" << endl;
        }

        digitMatchScores.emplace_back(digit, matchScore);
    }

    sort(digitMatchScores.begin(), digitMatchScores.end(), 
         [](const pair<int, double>& a, const pair<int, double>& b) {
             return a.second > b.second;
         });

    return to_string(digitMatchScores[0].first);
}

int main() {
    fs::path current_dir = fs::current_path();

    // 读取原始图像
    string original_path = "resources/test_image_2.png";
    fs::path full_original = current_dir / original_path;
    Mat original_img = imread(full_original.string());

    if (original_img.empty()) {
        cerr << "\n错误：无法读取原始图像！请确认路径：" << full_original << endl;
        return -1;
    }
    cout << "成功读取原始图像：" << full_original << endl;

    Mat hsv_filtered;
    Mat original_with_all = original_img.clone();
    Mat original_with_box = original_img.clone();


    // HSV筛选并保存中间图
    Mat hsv_img;
    cvtColor(original_img, hsv_img, COLOR_BGR2HSV);
    vector<Mat> hsv_ch(3);
    split(hsv_img, hsv_ch);
    Mat S = hsv_ch[1], V = hsv_ch[2];

    Mat mask_S, mask_V, final_mask;
    inRange(S, 0, 50, mask_S);
    inRange(V, 250, 255, mask_V);
    final_mask = mask_S & mask_V;

    original_img.copyTo(hsv_filtered, final_mask);
    fs::path hsv_save = current_dir / "hsv_filtered.jpg";
    if (imwrite(hsv_save.string(), hsv_filtered)) {
        cout << "\n1. 保存HSV筛选图 → " << hsv_save.filename() << endl;
    } else {
        cerr << "错误：无法保存 hsv_filtered.jpg！" << endl;
        return -1;
    }

    // 轮廓提取与三重筛选
    Mat gray;
    cvtColor(hsv_filtered, gray, COLOR_BGR2GRAY);
    GaussianBlur(gray, gray, Size(5, 5), 0);
    Mat binary;
    adaptiveThreshold(gray, binary, 255, ADAPTIVE_THRESH_GAUSSIAN_C, THRESH_BINARY_INV, 15, 3);
    Mat kernel = getStructuringElement(MORPH_RECT, Size(3, 3));
    morphologyEx(binary, binary, MORPH_CLOSE, kernel, Point(-1, -1), 3);

    vector<vector<Point>> contours;
    findContours(binary, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    cout << "\n检测到初始轮廓：" << contours.size() << "个" << endl;

    vector<pair<Rect, double>> area_ok;
    for (auto& cnt : contours) {
        Rect r = boundingRect(cnt);
        double area = contourArea(cnt);
        float ar = (float)r.width / r.height;
        if (area >= 1800 && area <= 6000 && ar > 0.2 && ar < 1.5) {
            area_ok.emplace_back(r, area);
        }
    }
    cout << "面积筛选后：" << area_ok.size() << "个轮廓" << endl;

    sort(area_ok.begin(), area_ok.end(), sortByRectX);
    vector<pair<Rect, double>> dist_ok = filterByDistance(area_ok);
    cout << "距离筛选后：" << dist_ok.size() << "个轮廓" << endl;

    vector<pair<Rect, double>> final_ok = filterByContinuousRule(dist_ok);
    if (final_ok.empty()) {
        cerr << "错误：无符合规则的轮廓！" << endl;
        return -1;
    }
    cout << "最终有效轮廓：" << final_ok.size() << "个" << endl;


    // 提取并保存最大面积绿色框内容
    string maxBoxSavePath = (current_dir / "max_area_box_content.jpg").string();
    Mat maxBoxContent = extractMaxAreaBoxContent(original_img, final_ok, maxBoxSavePath);


    // 数字匹配
    string bestMatchDigit = "N/A";
    if (!maxBoxContent.empty()) {
        bestMatchDigit = getBestMatchDigit(maxBoxContent, (current_dir / "model").string());
        cout << "📌 最大面积绿色框内数字识别结果：" << bestMatchDigit << endl;
    }


    // 绘制标注
    Scalar green(0,255,0), red(0,0,255), white(255,255,255), blue(255,0,0), yellow(0,255,255);
    int box_thick = 2, text_thick = 2;
    double text_scale = 0.5;

    // 找到最大面积框
    double maxArea = 0.0;
    Rect maxAreaRect;
    for (const auto& pair : final_ok) {
        if (pair.second > maxArea) {
            maxArea = pair.second;
            maxAreaRect = pair.first;
        }
    }

    // 绘制所有框与标注
    for (int i = 0; i < final_ok.size(); i++) {
        Rect r = final_ok[i].first;
        double area = final_ok[i].second;
        string area_txt = "Area:" + to_string((int)area);
        string idx_txt = "#" + to_string(i+1);

        // 最大框黄色加粗，其他框绿色
        if (r == maxAreaRect) {
            rectangle(original_with_all, r, yellow, 3);
            putText(original_with_all, "MAX Area:" + to_string((int)area), Point(r.x, r.y-10), 
                    FONT_HERSHEY_SIMPLEX, text_scale, yellow, text_thick);
            
            if (bestMatchDigit != "N/A") {
                putText(original_with_all, "Digit:" + bestMatchDigit, 
                        Point(r.x, r.y + r.height + 25), 
                        FONT_HERSHEY_SIMPLEX, 0.7, blue, 2);
            }
        } else {
            rectangle(original_with_all, r, green, box_thick);
            putText(original_with_all, area_txt, Point(r.x, r.y-10), 
                    FONT_HERSHEY_SIMPLEX, text_scale, green, text_thick);
        }
        putText(original_with_all, idx_txt, Point(r.x + r.width/2 -6, r.y + r.height/2 +4), 
                FONT_HERSHEY_SIMPLEX, text_scale, white, text_thick);

        // 绘制距离
        if (i < final_ok.size()-1) {
            Rect r2 = final_ok[i+1].first;
            Point2f c1(r.x+r.width/2, r.y+r.height/2);
            Point2f c2(r2.x+r2.width/2, r2.y+r2.height/2);
            double dist = calculateCenterDistance(r, r2);
            string dist_txt = "Dist:" + to_string((int)dist) + "px";
            
            line(original_with_all, c1, c2, red, 1, LINE_AA);
            putText(original_with_all, dist_txt, Point((c1.x+c2.x)/2, (c1.y+c2.y)/2 -12), 
                    FONT_HERSHEY_SIMPLEX, 0.45, red, 1);
        }

        // 仅框图绘制
        if (r == maxAreaRect) {
            rectangle(original_with_box, r, yellow, 3);
        } else {
            rectangle(original_with_box, r, green, box_thick);
        }
    }

    // 保存结果图
    fs::path all_save = current_dir / "original_with_all.jpg";
    fs::path box_save = current_dir / "original_with_box.jpg";
    if (imwrite(all_save.string(), original_with_all)) {
        cout << "\n2. 保存原图+全标注 → " << all_save.filename() << endl;
    } else {
        cerr << "错误：无法保存 original_with_all.jpg！" << endl;
        return -1;
    }

    if (imwrite(box_save.string(), original_with_box)) {
        cout << "3. 保存原图+仅框 → " << box_save.filename() << endl;
    } else {
        cerr << "错误：无法保存 original_with_box.jpg！" << endl;
        return -1;
    }


    // 显示结果
    imshow("1. HSV筛选图", hsv_filtered);
    imshow("2. 原图+全标注（含数字结果）", original_with_all);
    imshow("3. 原图+仅框", original_with_box);
    if (!maxBoxContent.empty()) {
        imshow("4. 最大面积绿色框内内容", maxBoxContent);
    }

    cout << "\n=== 保存完成 ===" << endl;

    waitKey(0);
    destroyAllWindows();
    return 0;
}
