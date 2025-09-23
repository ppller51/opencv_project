#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <sstream>
#include <filesystem>
using namespace cv;
using namespace std;
namespace fs = std::filesystem;

void createOutputDirectory() {
    if (!fs::exists("output")) {
        if (fs::create_directory("output")) {
            cout << "输出文件夹 'output' 创建成功" << endl;
        } else {
            cerr << "输出文件夹 'output' 创建失败" << endl;
        }
    }
}

string generateOutputPath(const string& stepName) {
    stringstream ss;
    ss << "output/" << stepName << ".png";
    return ss.str();
}

bool saveImage(const Mat& image, const string& stepName) {
    if (image.empty()) {
        cerr << "保存失败：图片为空（步骤：" << stepName << "）" << endl;
        return false;
    }

    string path = generateOutputPath(stepName);
    bool isSaved = imwrite(path, image);
    if (isSaved) {
        cout << "已保存：" << path << endl;
    } else {
        cerr << "保存失败：" << path << endl;
    }
    return isSaved;
}

// 加载图片（失败会提示）
Mat loadImage(const string& imagePath) {
    Mat image = imread(imagePath);
    if (image.empty()) {
        cerr << "[错误] 无法加载图片：" << imagePath << endl;
    } else {
        cout << "[提示] 图片加载成功：" << imagePath 
             << "（尺寸：" << image.cols << "宽 x " << image.rows << "高）" << endl;
    }
    return image;
}

// BGR转灰度图
Mat convertToGray(const Mat& inputImage) {
    if (inputImage.empty()) return Mat();
    Mat grayImage;
    cvtColor(inputImage, grayImage, COLOR_BGR2GRAY);
    return grayImage;
}

// BGR转HSV图
Mat convertToHSV(const Mat& inputImage) {
    if (inputImage.empty()) return Mat();
    Mat hsvImage;
    cvtColor(inputImage, hsvImage, COLOR_BGR2HSV);
    return hsvImage;
}

// 均值滤波
Mat applyMeanFiltering(const Mat& inputImage, Size kernelSize = Size(5, 5)) {
    if (inputImage.empty()) return Mat();
    Mat result;
    blur(inputImage, result, kernelSize);
    return result;
}

// 高斯滤波
Mat applyGaussianFiltering(const Mat& inputImage, Size kernelSize = Size(5, 5), double sigmaX = 0) {
    if (inputImage.empty()) return Mat();
    Mat result;
    GaussianBlur(inputImage, result, kernelSize, sigmaX);
    return result;
}

// 在图片上画圆、矩形和文字
void drawShapesAndText(Mat& image) {
    if (image.empty()) return;
    circle(image, Point(100, 100), 50, Scalar(0, 0, 255), 2);  // 红色圆
    rectangle(image, Point(200, 200), Point(400, 400), Scalar(255, 0, 0), 2);  // 蓝色矩形
    putText(image, "Hello, OpenCV", Point(50, 50), FONT_HERSHEY_SIMPLEX, 1, Scalar(255, 255, 255), 2);  // 白色文字
}

// 图片旋转（以中心为旋转点）
Mat rotateImage(const Mat& inputImage, double angle) {
    if (inputImage.empty()) return Mat();
    Point2f center(inputImage.cols / 2.0, inputImage.rows / 2.0);  // 旋转中心
    Mat rotMat = getRotationMatrix2D(center, angle, 1.0);  // 生成旋转矩阵
    Mat rotatedImage;
    warpAffine(inputImage, rotatedImage, rotMat, inputImage.size()); 
    return rotatedImage;
}

// 图片裁剪
Mat cropImage(const Mat& inputImage, Rect roi = Rect()) {
    if (inputImage.empty()) return Mat();
    // 裁左上角1/4
    if (roi.empty()) {
        roi = Rect(0, 0, inputImage.cols / 2, inputImage.rows / 2);
    }
    roi.x = max(0, roi.x);
    roi.y = max(0, roi.y);
    roi.width = min(inputImage.cols - roi.x, roi.width);
    roi.height = min(inputImage.rows - roi.y, roi.height);
    return inputImage(roi).clone();
}

// 全局提取红色区域（含红、粉、紫等偏红颜色）
Mat extractGlobalRedMask(const Mat& hsvImage) {
    if (hsvImage.empty()) return Mat();
    Mat mask1, mask2, mask3, mask4;
    // 红色在HSV中分两个区间，加上粉、紫区间，覆盖所有偏红颜色
    inRange(hsvImage, Scalar(0, 50, 60), Scalar(20, 255, 255), mask1);   // 橙红
    inRange(hsvImage, Scalar(170, 50, 60), Scalar(179, 255, 255), mask2); // 紫红
    inRange(hsvImage, Scalar(140, 30, 120), Scalar(169, 255, 255), mask3); // 洋红
    inRange(hsvImage, Scalar(120, 30, 120), Scalar(139, 255, 255), mask4); // 偏紫

    Mat redMask = mask1 | mask2 | mask3 | mask4;  // 合并所有红色区域
    // 形态学优化：先填洞（闭运算），再去小噪声（开运算）
    Mat kernelClose = getStructuringElement(MORPH_ELLIPSE, Size(7, 7));
    Mat kernelOpen = getStructuringElement(MORPH_ELLIPSE, Size(3, 3));
    morphologyEx(redMask, redMask, MORPH_CLOSE, kernelClose, Point(-1, -1), 2);
    morphologyEx(redMask, redMask, MORPH_OPEN, kernelOpen, Point(-1, -1), 1);
    return redMask;
}

// 优化左下角红色区域（用GrabCut算法精准分割，只保留最大区域）
Mat refineRedROI(const Mat& bgrImage, const Rect& roiRect) {
    if (bgrImage.empty() || roiRect.empty()) return Mat();
    Mat roi = bgrImage(roiRect).clone();  // 提取左下角区域
    Mat hsvROI = convertToHSV(roi);
    if (hsvROI.empty()) return Mat();

    // 初步提取ROI内的红色
    Mat seed1, seed2;
    inRange(hsvROI, Scalar(155, 55, 70), Scalar(179, 255, 255), seed1); // 洋红
    inRange(hsvROI, Scalar(128, 55, 70), Scalar(154, 255, 255), seed2); // 紫红
    Mat seedMask = seed1 | seed2;

    // 优化种子区域：填洞、扩大、去噪
    Mat kernelClose = getStructuringElement(MORPH_ELLIPSE, Size(7, 7));
    Mat kernelDilate = getStructuringElement(MORPH_ELLIPSE, Size(3, 3));
    Mat kernelOpen = getStructuringElement(MORPH_ELLIPSE, Size(5, 5));
    morphologyEx(seedMask, seedMask, MORPH_CLOSE, kernelClose, Point(-1, -1), 2);
    dilate(seedMask, seedMask, kernelDilate);
    morphologyEx(seedMask, seedMask, MORPH_OPEN, kernelOpen, Point(-1, -1), 1);

    // GrabCut精准分割：用种子区分前景（红）和背景
    Mat gcMask(seedMask.size(), CV_8UC1, Scalar(GC_PR_BGD));  // 初始标记为"可能背景"
    Mat kernelErode = getStructuringElement(MORPH_ELLIPSE, Size(7, 7));
    Mat sureFG, probFG;
    erode(seedMask, sureFG, kernelErode);  // 确定前景（种子缩小）
    dilate(seedMask, probFG, kernelErode); // 可能前景（种子扩大）
    
    gcMask.setTo(GC_FGD, sureFG > 0);       // 标记"确定前景"
    gcMask.setTo(GC_PR_FGD, (probFG > 0) & (sureFG == 0)); // 标记"可能前景"
    // 边界设为"确定背景"，避免分割越界
    int borderPad = 8;
    gcMask.rowRange(0, borderPad).setTo(GC_BGD);
    gcMask.rowRange(gcMask.rows - borderPad, gcMask.rows).setTo(GC_BGD);
    gcMask.colRange(0, borderPad).setTo(GC_BGD);
    gcMask.colRange(gcMask.cols - borderPad, gcMask.cols).setTo(GC_BGD);

    // 执行GrabCut分割
    Mat bgdModel, fgdModel;
    grabCut(roi, gcMask, Rect(), bgdModel, fgdModel, 5, GC_INIT_WITH_MASK);

    // 提取分割结果（确定前景+可能前景）
    Mat roiGCMask = (gcMask == GC_FGD) | (gcMask == GC_PR_FGD);
    roiGCMask.convertTo(roiGCMask, CV_8UC1, 255);
    morphologyEx(roiGCMask, roiGCMask, MORPH_CLOSE, kernelClose, Point(-1, -1), 2);

    // 只保留最大的红色区域（去除小噪声区域）
    vector<vector<Point>> contours;
    findContours(roiGCMask, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    Mat finalROIMask = Mat::zeros(roiGCMask.size(), CV_8UC1);
    if (!contours.empty()) {
        double maxArea = 0;
        int maxContourIdx = -1;
        // 找到面积最大的轮廓
        for (int i = 0; i < (int)contours.size(); i++) {
            double area = contourArea(contours[i]);
            if (area > maxArea) {
                maxArea = area;
                maxContourIdx = i;
            }
        }
        // 填充最大轮廓
        if (maxContourIdx != -1) {
            drawContours(finalROIMask, contours, maxContourIdx, Scalar(255), FILLED);
        }
    }
    return finalROIMask;
}

// 红色区域后处理（二值化+膨胀+腐蚀+补洞，让区域更完整）
Mat postProcessRedMask(const Mat& redMask) {
    if (redMask.empty()) return Mat();
    Mat processedMask = redMask.clone();

    // 二值化：确保只有黑白两色（255=红，0=背景）
    threshold(processedMask, processedMask, 100, 255, THRESH_BINARY);

    // 形态学操作：先膨胀（扩大红色区域），再腐蚀（恢复原大小，平滑边缘）
    Mat kernel = getStructuringElement(MORPH_RECT, Size(3, 3));
    dilate(processedMask, processedMask, kernel);
    erode(processedMask, processedMask, kernel);

    // 漫水填充补洞：从图片边缘填充背景，反转后合并，填补红色区域内的小洞
    Mat floodMask;
    copyMakeBorder(processedMask, floodMask, 1, 1, 1, 1, BORDER_CONSTANT, Scalar(0));
    floodFill(floodMask, Point(0, 0), Scalar(255));
    Mat floodInv;
    bitwise_not(floodMask, floodInv);
    Mat floodInvCrop = floodInv(Rect(1, 1, processedMask.cols, processedMask.rows));
    processedMask = processedMask | floodInvCrop;

    return processedMask;
}

// 提取轮廓并计算面积
void extractContoursWithArea(const Mat& mask, double minArea, 
                             vector<vector<Point>>& contours, 
                             vector<double>& areas) {
    contours.clear();
    areas.clear();
    if (mask.empty()) return;

    // 提取图片中的外部轮廓
    findContours(mask, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    // 计算每个轮廓的面积
    for (const auto& contour : contours) {
        double area = contourArea(contour);  //（单位：像素²）
        if (area >= minArea) {
            areas.push_back(area);
        } else {
            vector<vector<Point>> tempContours;
            for (const auto& c : contours) {
                if (contourArea(c) >= minArea) {
                    tempContours.push_back(c);
                }
            }
            contours = tempContours;
            break;
        }
    }

    if (contours.size() != areas.size()) {
        areas.clear();
        for (const auto& contour : contours) {
            areas.push_back(contourArea(contour));
        }
    }
}


void printContourAreaInfo(const vector<double>& areas) {
    cout << "            轮廓面积统计                " << endl;
    if (areas.empty()) {
        cout << "未检测到有效轮廓（可能没有红色目标，或被过滤）" << endl;
        return;
    }

    // 打印每个轮廓的面积
    for (size_t i = 0; i < areas.size(); i++) {
        cout << "轮廓 " << (i + 1) << " 面积: " 
             << fixed << setprecision(1) << areas[i] << " 像素²" << endl;
    }

    // 计算并打印总面积、平均面积
    double totalArea = 0.0;
    for (double area : areas) {
        totalArea += area;
    }
    double avgArea = totalArea / areas.size();

    cout << "总轮廓面积: " << fixed << setprecision(1) << totalArea << " 像素²" << endl;
    cout << "平均轮廓面积: " << fixed << setprecision(1) << avgArea << " 像素²" << endl;
}

// 绘制轮廓和矩形框
Mat drawContourOnly(const Mat& bgrImage, const vector<vector<Point>>& contours) {
    if (bgrImage.empty() || contours.empty()) {
        return bgrImage.clone();
    }

    Mat contourImage = bgrImage.clone();
    Scalar contourColor = Scalar(0, 0, 255); // 轮廓颜色：红色
    Scalar bboxColor = Scalar(0, 255, 0);    // 矩形框颜色：绿色
    int thickness = 2; // 线条粗细

    // 遍历所有轮廓，画轮廓和矩形框
    for (size_t i = 0; i < contours.size(); i++) {
        drawContours(contourImage, contours, (int)i, contourColor, thickness);
        Rect bbox = boundingRect(contours[i]); // 生成轮廓的外接矩形
        rectangle(contourImage, bbox, bboxColor, thickness);
    }

    return contourImage;
}

int main() {
    string imagePath = "resources/test_image.png"; 
    Mat inputImage = loadImage(imagePath);
    if (inputImage.empty()) { 
        cerr << "[错误] 图片加载失败，程序退出" << endl;
        return -1;
    }
    createOutputDirectory();

    //转灰度图和HSV图
    Mat grayImage = convertToGray(inputImage);
    Mat hsvImage = convertToHSV(inputImage);
    saveImage(grayImage, "1_灰度图");
    saveImage(hsvImage, "1_HSV图");

    // 图片滤波：均值滤波和高斯滤波
    Mat meanFiltered = applyMeanFiltering(inputImage);
    Mat gaussianFiltered = applyGaussianFiltering(inputImage);
    saveImage(meanFiltered, "2_均值滤波图");
    saveImage(gaussianFiltered, "2_高斯滤波图");

    // 画形状文字、旋转35度、裁剪
    Mat imageWithShapes = inputImage.clone();
    drawShapesAndText(imageWithShapes);
    Mat rotatedImage = rotateImage(inputImage, 35);
    Mat croppedImage = cropImage(inputImage);
    saveImage(imageWithShapes, "3_带形状文字图");
    saveImage(rotatedImage, "3_旋转35度图");
    saveImage(croppedImage, "3_裁剪1-4图");

    // 红色区域提取：全局提取 + 左下角优化
    Mat globalRedMask = extractGlobalRedMask(hsvImage);
    int imgHeight = inputImage.rows, imgWidth = inputImage.cols;
    Rect bottomLeftROI(0, int(imgHeight * 0.55), int(imgWidth * 0.55), imgHeight - int(imgHeight * 0.55));
    Mat refinedROIMask = refineRedROI(inputImage, bottomLeftROI);
    // 合并全局红色区域和优化后的左下角区域
    Mat combinedRedMask = globalRedMask.clone();
    if (!refinedROIMask.empty()) {
        refinedROIMask.copyTo(combinedRedMask(bottomLeftROI));
    }
    saveImage(globalRedMask, "4_全局红色区域");
    saveImage(refinedROIMask, "4_优化后左下角红色区域");
    saveImage(combinedRedMask, "4_合并红色区域");

    // 红色区域后处理：补洞、平滑
    Mat processedRedMask = postProcessRedMask(combinedRedMask);
    saveImage(processedRedMask, "5_后处理红色区域");

    // 提取轮廓 + 计算面积 
    vector<vector<Point>> redContours;  
    vector<double> redAreas;            
    double minContourArea = 200.0;      
    extractContoursWithArea(processedRedMask, minContourArea, redContours, redAreas);
    printContourAreaInfo(redAreas);     

    // 绘制轮廓和矩形框
    Mat contourImage = drawContourOnly(inputImage, redContours);
    saveImage(contourImage, "6_带轮廓和矩形框图");

    // 9. 最终结果
    imshow("红色目标轮廓（无面积标注）", contourImage);
    cout << "所有处理完成！结果图片都在 'output' 文件夹里" << endl;
    waitKey(0);
    destroyAllWindows();

    return 0;
}
