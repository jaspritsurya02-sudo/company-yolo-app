import 'dart:math';
import 'package:flutter/material.dart';
import 'package:ultralytics_yolo/ultralytics_yolo.dart';

void main() => runApp(const MaterialApp(
      debugShowCheckedModeBanner: false,
      home: PersonTrackerPage(),
    ));

class _Detection {
  final Rect box;
  final double score;
  _Detection(this.box, this.score);
}

class _ByteTrack {
  final int id;
  Rect box;
  Offset velocity;
  double score;
  int missedFrames;
  int age;

  _ByteTrack({
    required this.id,
    required this.box,
    required this.score,
    this.missedFrames = 0,
    this.age = 1,
  }) : velocity = Offset.zero;

  Rect predict() => box.shift(velocity);

  void update(Rect newBox, double newScore) {
    final newCenter = newBox.center;
    final oldCenter = box.center;
    velocity = Offset(
      velocity.dx * 0.6 + (newCenter.dx - oldCenter.dx) * 0.4,
      velocity.dy * 0.6 + (newCenter.dy - oldCenter.dy) * 0.4,
    );
    box = newBox;
    score = newScore;
    missedFrames = 0;
    age++;
  }
}

class _ByteTracker {
  final List<_ByteTrack> _tracks = [];
  int _nextId = 1;
  int totalUniqueCount = 0;

  final double highThresh;
  final double lowThresh;
  final double matchIouThresh;
  final int maxMissedFrames;

  _ByteTracker({
    this.highThresh = 0.45,
    this.lowThresh = 0.15,
    this.matchIouThresh = 0.25,
    this.maxMissedFrames = 30,
  });

  double _iou(Rect a, Rect b) {
    final interLeft = max(a.left, b.left);
    final interTop = max(a.top, b.top);
    final interRight = min(a.right, b.right);
    final interBottom = min(a.bottom, b.bottom);
    final interArea =
        max(0.0, interRight - interLeft) * max(0.0, interBottom - interTop);
    final unionArea = a.width * a.height + b.width * b.height - interArea;
    return unionArea <= 0 ? 0.0 : interArea / unionArea;
  }

  List<_ByteTrack> update(List<_Detection> detections) {
    final highDets = <_Detection>[];
    final lowDets = <_Detection>[];

    for (final d in detections) {
      if (d.score >= highThresh) {
        highDets.add(d);
      } else if (d.score >= lowThresh) {
        lowDets.add(d);
      }
    }

    final predictedBoxes = _tracks.map((t) => t.predict()).toList();
    final matchedTrackIdx = <int>{};
    final matchedHighIdx = <int>{};

    // STAGE 1: High-Confidence Detections
    for (int d = 0; d < highDets.length; d++) {
      int bestT = -1;
      double bestIou = matchIouThresh;
      for (int t = 0; t < _tracks.length; t++) {
        if (matchedTrackIdx.contains(t)) continue;
        final score = _iou(predictedBoxes[t], highDets[d].box);
        if (score > bestIou) {
          bestIou = score;
          bestT = t;
        }
      }
      if (bestT != -1) {
        _tracks[bestT].update(highDets[d].box, highDets[d].score);
        matchedTrackIdx.add(bestT);
        matchedHighIdx.add(d);
      }
    }

    // STAGE 2: Low-Confidence Detections
    for (int d = 0; d < lowDets.length; d++) {
      int bestT = -1;
      double bestIou = 0.20;
      for (int t = 0; t < _tracks.length; t++) {
        if (matchedTrackIdx.contains(t)) continue;
        final score = _iou(predictedBoxes[t], lowDets[d].box);
        if (score > bestIou) {
          bestIou = score;
          bestT = t;
        }
      }
      if (bestT != -1) {
        _tracks[bestT].update(lowDets[d].box, lowDets[d].score);
        matchedTrackIdx.add(bestT);
      }
    }

    // Missed frames
    for (int t = _tracks.length - 1; t >= 0; t--) {
      if (!matchedTrackIdx.contains(t)) {
        _tracks[t].missedFrames++;
        if (_tracks[t].missedFrames > maxMissedFrames) {
          _tracks.removeAt(t);
        }
      }
    }

    // New Tracks
    for (int d = 0; d < highDets.length; d++) {
      if (!matchedHighIdx.contains(d)) {
        _tracks.add(
          _ByteTrack(
            id: _nextId++,
            box: highDets[d].box,
            score: highDets[d].score,
          ),
        );
        totalUniqueCount++;
      }
    }

    return List.unmodifiable(_tracks.where((t) => t.missedFrames == 0));
  }

  void reset() {
    _tracks.clear();
    _nextId = 1;
    totalUniqueCount = 0;
  }
}

class _PersonBoxPainter extends CustomPainter {
  final List<_ByteTrack> tracks;
  _PersonBoxPainter(this.tracks);

  @override
  void paint(Canvas canvas, Size size) {
    final boxPaint = Paint()
      ..color = Colors.greenAccent
      ..style = PaintingStyle.stroke
      ..strokeWidth = 3.0;

    final bgPaint = Paint()..color = Colors.greenAccent;

    for (final track in tracks) {
      final rect = Rect.fromLTRB(
        track.box.left * size.width,
        track.box.top * size.height,
        track.box.right * size.width,
        track.box.bottom * size.height,
      );

      canvas.drawRect(rect, boxPaint);

      final textPainter = TextPainter(
        text: TextSpan(
          text: 'ID: ${track.id}',
          style: const TextStyle(
            color: Colors.black,
            fontSize: 14,
            fontWeight: FontWeight.bold,
          ),
        ),
        textDirection: TextDirection.ltr,
      )..layout();

      final labelRect = Rect.fromLTWH(
        rect.left,
        max(0, rect.top - textPainter.height - 6),
        textPainter.width + 10,
        textPainter.height + 4,
      );
      canvas.drawRect(labelRect, bgPaint);
      textPainter.paint(canvas, Offset(labelRect.left + 5, labelRect.top + 2));
    }
  }

  @override
  bool shouldRepaint(covariant _PersonBoxPainter oldDelegate) => true;
}

class PersonTrackerPage extends StatefulWidget {
  const PersonTrackerPage({super.key});

  @override
  State<PersonTrackerPage> createState() => _PersonTrackerPageState();
}

class _PersonTrackerPageState extends State<PersonTrackerPage> {
  final YOLOViewController _controller = YOLOViewController();
  final _ByteTracker _tracker = _ByteTracker();

  double _confidence = 0.45;
  double _iou = 0.50;
  int _activeCount = 0;
  int _totalUnique = 0;
  List<_ByteTrack> _activeTracks = [];

  void _onDetectionResult(List<YOLOResult> results) {
    final rawDets = <_Detection>[];

    for (final r in results) {
      if (r.className.toLowerCase() != 'person') continue;

      final box = r.normalizedBox;
      if (r.confidence < 0.15) continue;

      // Leg / partial false detection filters
      if (box.height < 0.22 || box.width < 0.09) continue;
      final ratio = box.height / (box.width + 1e-6);
      if (ratio < 1.1 || ratio > 4.5) continue;
      if (box.top > 0.65) continue;

      rawDets.add(_Detection(box, r.confidence));
    }

    // Duplicate/inner box removal
    rawDets.sort((a, b) =>
        (b.box.width * b.box.height).compareTo(a.box.width * a.box.height));
    final cleanDets = <_Detection>[];
    for (final det in rawDets) {
      bool isInsideAnother = false;
      for (final kept in cleanDets) {
        final interLeft = max(kept.box.left, det.box.left);
        final interTop = max(kept.box.top, det.box.top);
        final interRight = min(kept.box.right, det.box.right);
        final interBottom = min(kept.box.bottom, det.box.bottom);
        final interArea =
            max(0.0, interRight - interLeft) * max(0.0, interBottom - interTop);
        final boxArea = det.box.width * det.box.height;
        if (boxArea > 0 && (interArea / boxArea) > 0.55) {
          isInsideAnother = true;
          break;
        }
      }
      if (!isInsideAnother) {
        cleanDets.add(det);
      }
    }

    final tracks = _tracker.update(cleanDets);
    if (!mounted) return;
    setState(() {
      _activeTracks = tracks;
      _activeCount = tracks.length;
      _totalUnique = _tracker.totalUniqueCount;
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.black,
      body: Stack(
        fit: StackFit.expand,
        children: [
          YOLOView(
            controller: _controller,
            modelPath: 'assets/models/yolo11n.tflite',
            task: YOLOTask.detect,
            showNativeUI: false,
            onResult: _onDetectionResult,
          ),
          IgnorePointer(
            child: CustomPaint(
              painter: _PersonBoxPainter(_activeTracks),
            ),
          ),

          // Top-Left: App Name
          const SafeArea(
            child: Align(
              alignment: Alignment.topLeft,
              child: Padding(
                padding: EdgeInsets.all(14),
                child: Text(
                  'kritilabs_vaiot',
                  style: TextStyle(
                    color: Colors.white,
                    fontSize: 18,
                    fontWeight: FontWeight.bold,
                    shadows: [Shadow(blurRadius: 6, color: Colors.black)],
                  ),
                ),
              ),
            ),
          ),

          // Top-Right (Side): Person Count Box
          SafeArea(
            child: Align(
              alignment: Alignment.topRight,
              child: Padding(
                padding: const EdgeInsets.all(12),
                child: Container(
                  padding:
                      const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
                  decoration: BoxDecoration(
                    color: Colors.black.withValues(alpha: 0.72),
                    borderRadius: BorderRadius.circular(14),
                    border: Border.all(
                      color: Colors.greenAccent.withValues(alpha: 0.7),
                      width: 1.2,
                    ),
                  ),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.end,
                    children: [
                      const Text(
                        'COUNT',
                        style: TextStyle(
                          color: Colors.white70,
                          fontSize: 10,
                          fontWeight: FontWeight.bold,
                          letterSpacing: 1.0,
                        ),
                      ),
                      const SizedBox(height: 6),
                      _countRow('Active', '$_activeCount', Colors.greenAccent),
                      const SizedBox(height: 4),
                      _countRow('Total', '$_totalUnique', Colors.amber),
                      const SizedBox(height: 6),
                      GestureDetector(
                        onTap: () {
                          _tracker.reset();
                          setState(() {
                            _activeTracks = [];
                            _activeCount = 0;
                            _totalUnique = 0;
                          });
                        },
                        child: Container(
                          padding: const EdgeInsets.symmetric(
                              horizontal: 8, vertical: 4),
                          decoration: BoxDecoration(
                            color: Colors.white.withValues(alpha: 0.15),
                            borderRadius: BorderRadius.circular(8),
                          ),
                          child: const Row(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              Icon(Icons.refresh,
                                  color: Colors.white, size: 14),
                              SizedBox(width: 4),
                              Text(
                                'Reset',
                                style: TextStyle(
                                    color: Colors.white, fontSize: 11),
                              ),
                            ],
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),

          // Bottom sliders
          Positioned(
            left: 16,
            right: 16,
            bottom: 24,
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                _sliderRow('Confidence', _confidence, 0.15, 0.90, (v) {
                  setState(() => _confidence = v);
                  _controller.setConfidenceThreshold(v);
                }),
                _sliderRow('IoU', _iou, 0.10, 0.90, (v) {
                  setState(() => _iou = v);
                  _controller.setIoUThreshold(v);
                }),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _countRow(String label, String value, Color color) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Text(
          '$label: ',
          style: const TextStyle(color: Colors.white70, fontSize: 12),
        ),
        Text(
          value,
          style: TextStyle(
            color: color,
            fontSize: 16,
            fontWeight: FontWeight.bold,
          ),
        ),
      ],
    );
  }

  Widget _sliderRow(
    String label,
    double value,
    double min,
    double max,
    ValueChanged<double> onChanged,
  ) {
    return Row(
      children: [
        SizedBox(
          width: 90,
          child: Text(
            '$label: ${value.toStringAsFixed(2)}',
            style: const TextStyle(color: Colors.white, fontSize: 12),
          ),
        ),
        Expanded(
          child: Slider(
            value: value,
            min: min,
            max: max,
            onChanged: onChanged,
          ),
        ),
      ],
    );
  }
}
