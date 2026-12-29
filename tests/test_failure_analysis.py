from surface_intelligence.evaluation.failure_analysis import summarize_conditions


def test_condition_summary_averages_per_image_scores():
    records = [
        {
            "filename": "room_a.jpg",
            "wall_iou": 0.5,
            "wall_dice": 0.6,
            "floor_iou": 0.7,
            "floor_dice": 0.8,
            "foreground_macro_iou": 0.6,
            "foreground_macro_dice": 0.7,
        },
        {
            "filename": "room_b.jpg",
            "wall_iou": 0.7,
            "wall_dice": 0.8,
            "floor_iou": 0.5,
            "floor_dice": 0.6,
            "foreground_macro_iou": 0.6,
            "foreground_macro_dice": 0.7,
        },
    ]
    tags = {
        "room_a.jpg": ["low_light", "occlusion"],
        "room_b.jpg": ["low_light"],
    }

    summary = summarize_conditions(records, tags)
    assert summary["low_light"]["images"] == 2
    assert summary["low_light"]["wall_iou"] == 0.6
    assert summary["occlusion"]["images"] == 1
    assert summary["occlusion"]["foreground_macro_iou"] == 0.6
