import 'dart:math';
import 'package:flutter/material.dart';
import 'package:ultralytics_yolo/ultralytics_yolo.dart';

void main() => runApp(const MaterialApp(
      debugShowCheckedModeBanner: false,
      home: PersonTrackerPage(),
    ));

class _Track {
  final int id;
  Rect box;
  int missedFrames;
  _Track({required this.id, required this.box, this.missedFrames = 0});
}

class _SimpleIoUTracker {
  final List<_Track> _tracks = [];
  int _nextId = 1;
  int totalUniqueCount = 0;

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

  List<_Track> update(List<Rect> detections, {double iouThreshold = 0.3}) {
    final matchedTrackIndices = <int>{};
    for (final det in detections) {
      int bestIdx = -1;
      double bestIou = iouThreshold;
      for (int i = 0; i < _tracks.length; i++) {
        if (matchedTrackIndices.contains(i)) continue;
        final score = _iou(_tracks[i].box, det);
        if (score > bestIou) {
          bestIou = score;
          bestIdx = i;
        }
      }
      if (bestIdx != -1) {
        _tracks[bestIdx].box = det;
        _tracks[bestIdx].missedFrames = 0;
        matchedTrackIndices.add(bestIdx);
      } else {
        final newTrack = _Track(id: _nextId++, box: det);
        _tracks.add(newTrack);
        matchedTrackIndices.add(_tracks.length - 1);
        totalUniqueCount++;
      }
    }

    for (int i = 0; i < _tracks.length; i++) {
      if (!matchedTrackIndices.contains(i)) {
        _tracks[i].missedFrames++;
      }
    }
    _tracks.removeWhere((t) => t.missedFrames > 15);
    return List.unmodifiable(_tracks.where((t) => t.missedFrames == 0));
  }

  void reset() {
    _tracks.clear();
    _nextId = 1;
    totalUniqueCount = 0;
  }
}

class PersonTrackerPage extends StatefulWidget {
  const PersonTrackerPage({super.key});

  @override
  State<PersonTrackerPage> createState() => _PersonTrackerPageState();
}

class _PersonTrackerPageState extends State<PersonTrackerPage> {
  final YOLOViewController _controller = YOLOViewController();
  final _SimpleIoUTracker _tracker = _SimpleIoUTracker();

  double _confidence = 0.25;
  double _iou = 0.50;
  int _activeCount = 0;
  int _totalUnique = 0;
  List<int> _activeIds = [];

  void _onDetectionResult(List<YOLOResult> results) {
    final personBoxes = <Rect>[];
    for (final r in results) {
      if (r.className.toLowerCase() == 'person') {
        personBoxes.add(r.boundingBox);
      }
    }
    final activeTracks = _tracker.update(personBoxes);
    if (!mounted) return;
    setState(() {
      _activeCount = activeTracks.length;
      _totalUnique = _tracker.totalUniqueCount;
      _activeIds = activeTracks.map((t) => t.id).toList();
    });
  }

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
            onResult: _onDetectionResult,
          ),
          SafeArea(
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  const Text(
                    'Krittylab_vaiot',
                    style: TextStyle(
                      color: Colors.white,
                      fontSize: 20,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                  const SizedBox(height: 8),
                  Row(
                    mainAxisAlignment: MainAxisAlignment.center,
                    children: [
                      _statChip('Active', '$_activeCount', Colors.greenAccent),
                      const SizedBox(width: 10),
                      _statChip('Total', '$_totalUnique', Colors.amber),
                      const SizedBox(width: 10),
                      IconButton(
                        onPressed: () {
                          _tracker.reset();
                          setState(() {
                            _activeCount = 0;
                            _totalUnique = 0;
                            _activeIds = [];
                          });
                        },
                        icon: const Icon(Icons.refresh, color: Colors.white),
                        tooltip: 'Reset Count',
                      ),
                    ],
                  ),
                  if (_activeIds.isNotEmpty)
                    Padding(
                      padding: const EdgeInsets.only(top: 6),
                      child: Text(
                        'IDs: ${_activeIds.join(", ")}',
                        style: const TextStyle(
                          color: Colors.white70,
                          fontSize: 12,
                        ),
                      ),
                    ),
                ],
              ),
            ),
          ),
          Positioned(
            left: 16,
            right: 16,
            bottom: 24,
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                _sliderRow('Confidence', _confidence, 0.05, 0.95, (v) {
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

  Widget _statChip(String label, String value, Color color) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
      decoration: BoxDecoration(
        color: Colors.black.withValues(alpha: 0.65),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: color, width: 1.2),
      ),
      child: Text(
        '$label: $value',
        style: TextStyle(color: color, fontWeight: FontWeight.bold),
      ),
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
