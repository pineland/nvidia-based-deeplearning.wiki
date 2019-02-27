## 3. Locating Object Coordinates using DetectNet
detectNet는 2D 이미지를 입력으로 받아들이고 탐지된 경계 상자의 좌표 목록을 출력한다. 개체 탐지 모델을 학습하기 위해, 우선 사전 학습된 ImageNet 인식 모델(예 : Googlenet)이 학습 데이터 세트에 포함된 경계 좌표 레이블과 소스 이미지와 함께 사용된다.  
  
다음 사전 학습된 DetectNet 모델이 자습서에 포함되어 있다.  
  1. ped-100 (single-class pedestrian detector)  
  2. multiped-500 (multi-class pedestrian + baggage detector)  
  3. facenet-120 (single-class facial recognition detector)  
  4. coco-airplane (MS COCO airplane class)  
  5. coco-bottle (MS COCO bottle class)  
  6. coco-chair (MS COCO chair class)  
  7. coco-dog (MS COCO dog class)  
  
### 3.1 Detection Data Formatting in DIGITS
예를 들어 [KITTI](http://www.cvlibs.net/datasets/kitti/eval_object.php), [MS-COCO](http://mscoco.org/) 등이 포함된 개체 탐지 데이터 세트. KITTI 데이터 세트를 사용하려면 이 KITTI 데이터 세트로의 DIGITS 개체 탐지 [자습서](https://github.com/NVIDIA/DIGITS/blob/digits-4.0/digits/extensions/data/objectDetection/README.md)를 따르십시오.