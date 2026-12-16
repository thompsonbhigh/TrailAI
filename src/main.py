import json
from pathlib import Path

total_images = 0
unclassified_images = 0
fully_classified_images = 0
partially_classified_images = 0
blank_images = 0
failed_images = 0
no_detection_images = 0

total_detections = 0
classified_detections = 0
unclassified_detections = 0
blank_detections = 0

predictions_path = Path('./output/predictions.json')
with open(predictions_path, 'r') as f:
    data = json.load(f)

predictions = data['predictions']

print('{:=^50}'.format(''))
print('{:^50}'.format('TRAIL AI'))
print('{:=^50}'.format(''))
print()

for prediction in predictions:
    total_images += 1
    local_classified_detections = 0
    local_blank_detections = 0

    print('Image:', Path(prediction['filepath']).name)

    detections = prediction.get('detections', [])
    if prediction.get('failures'):
        failed_images += 1
        print('\tStatus: Failed')
        print('\tReason:', ', '.join(prediction['failures']))
        continue

    if len(detections) == 0:
        no_detection_images += 1
        print('\tStatus: No Detections')
        continue

    for detection in detections:
        total_detections += 1

        if not detection.get('processed_classification'):
            unclassified_detections += 1
            continue

        detection_info = detection['processed_classification'].get('class').split(';')

        if detection_info[-1] == 'blank':
            blank_detections += 1
            local_blank_detections += 1
            continue

        if detection_info[-1] == 'no cv result':
            unclassified_detections += 1
            continue

        print('\tSpecies:', detection_info[-1].title())

        if detection_info[2] == '':
            print('\tOrder: Unknown')
        else:
            print('\tOrder:', detection_info[2].title())

        print('\tDetection Confidence: {:.2%}'.format(detection['conf']))
        print('\tClassification Confidence: {:.2%}'.format(detection['processed_classification'].get('score')))
        classified_detections += 1
        local_classified_detections += 1
        print()

    if local_classified_detections == len(detections):
        fully_classified_images += 1
        print('\tStatus: Fully Classified')
        print()
    elif local_blank_detections == len(detections):
        print('\tStatus: Blank')
        print()
        blank_images += 1
    elif local_classified_detections == 0:
        print('\tStatus: Unclassified')
        print()
        unclassified_images += 1
    else:
        print('\tStatus: Partially Classified')
        print()
        partially_classified_images += 1

assert total_images == fully_classified_images + partially_classified_images + unclassified_images + blank_images + no_detection_images + failed_images, 'total_images != total of image types'
assert total_detections == classified_detections + unclassified_detections + blank_detections, 'total_detections != total of detection types'
print()
print('{:=^50}'.format(''))
print('{:^50}'.format('SUMMARY'))
print('{:=^50}'.format(''))
print()
print('\tIMAGES')
print('\t\tTotal:', total_images)
print('\t\tFully Classified:', fully_classified_images)
print('\t\tPartially Classified:', partially_classified_images)
print('\t\tUnclassified:', unclassified_images)
print('\t\tBlank:', blank_images)
print('\t\tNo Detections:', no_detection_images)
print('\t\tFailed:', failed_images)
print()
print('\tDETECTIONS')
print('\t\tTotal:', total_detections)
print('\t\tClassified:', classified_detections)
print('\t\tUnclassified:', unclassified_detections)
print('\t\tBlank:', blank_detections)
print()
print('{:=^50}'.format(''))
