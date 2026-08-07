# Four-category task-image sample

This package contains a balanced sample of task/image pairs from the VCI benchmark.

- Categories: abstraction, combination, transformation, adaption
- Tasks per category: 3
- Total tasks/images: 12
- Image model: gpt-5.4-openrouter
- Random seed: 20260526
- Source task index: `outputs/cross_modal_grounding_20260525/selected_tasks.json`
- Source image batch: `outputs/poe_image_batch_nano_banana_full_20260525`

Files:

- `manifest.csv`: flat table for spreadsheet review.
- `manifest.json`: structured manifest.
- `tasks/`: one compact task JSON per sampled task.
- `images/`: copied PNG image for each sampled task.
- `prompts/`: copied T2I prompt used for each image.
- `contact_sheet.png`: visual preview of all sampled images.
