import 'package:flutter/material.dart';
import 'package:ultralytics_yolo/ultralytics_yolo.dart';

void main() {
  runApp(const MaterialApp(
    debugShowCheckedModeBanner: false,
    home: YoloCameraScreen(),
  ));
}

class YoloCameraScreen extends StatefulWidget {
  const YoloCameraScreen({super.key});

  @override
  State<YoloCameraScreen> createState() => _YoloCameraScreenState();
}

class _YoloCameraScreenState extends State<YoloCameraScreen> {
  final YOLOViewController _controller = YOLOViewController();

  double _confidence = 0.25;
  double _iou = 0.50;
  double _fps = 0.0;
  double _inferenceMs = 0.0;

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.black,
      body: Stack(
        children: [
          YOLOView(
            controller: _controller,
            modelPath: 'assets/models/yolo11n.tflite',
            task: YOLOTask.detect,
            confidenceThreshold: _confidence,
            iouThreshold: _iou,
            onPerformanceMetrics: (metrics) {
              if (mounted) {
                setState(() {
                  _fps = metrics.fps;
                  _inferenceMs = metrics.processingTimeMs;
                });
              }
            },
          ),
          SafeArea(
            child: Align(
              alignment: Alignment.topCenter,
              child: Padding(
                padding: const EdgeInsets.only(top: 12),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    const Text(
                      'DETECT',
                      style: TextStyle(color: Colors.white70, fontSize: 10, letterSpacing: 1.2),
                    ),
                    const Text(
                      'YOLO26n',
                      style: TextStyle(color: Colors.white, fontSize: 20, fontWeight: FontWeight.bold),
                    ),
                    Text(
                      '${_fps.toStringAsFixed(1)} FPS - ${_inferenceMs.toStringAsFixed(1)} ms',
                      style: const TextStyle(color: Colors.white, fontSize: 12),
                    ),
                  ],
                ),
              ),
            ),
          ),
          Positioned(
            left: 16,
            right: 16,
            bottom: 32,
            child: Container(
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
              decoration: BoxDecoration(
                color: Colors.black.withOpacity(0.45),
                borderRadius: BorderRadius.circular(16),
              ),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      const Text('Confidence', style: TextStyle(color: Colors.white, fontSize: 13)),
                      Text(_confidence.toStringAsFixed(2), style: const TextStyle(color: Colors.white, fontSize: 13)),
                    ],
                  ),
                  Slider(
                    value: _confidence,
                    min: 0.05,
                    max: 0.95,
                    activeColor: Colors.white,
                    inactiveColor: Colors.white30,
                    onChanged: (val) {
                      setState(() => _confidence = val);
                      _controller.setConfidenceThreshold(val);
                    },
                  ),
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      const Text('IoU', style: TextStyle(color: Colors.white, fontSize: 13)),
                      Text(_iou.toStringAsFixed(2), style: const TextStyle(color: Colors.white, fontSize: 13)),
                    ],
                  ),
                  Slider(
                    value: _iou,
                    min: 0.10,
                    max: 0.90,
                    activeColor: Colors.white,
                    inactiveColor: Colors.white30,
                    onChanged: (val) {
                      setState(() => _iou = val);
                      _controller.setIoUThreshold(val);
                    },
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}
