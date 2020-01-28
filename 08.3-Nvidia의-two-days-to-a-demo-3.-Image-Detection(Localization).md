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
예를 들어 [KITTI](http://www.cvlibs.net/datasets/kitti/eval_object.php), [MS-COCO](http://mscoco.org/) 등이 포함된 개체 탐지 데이터 세트. KITTI 데이터 세트를 사용하려면 이 KITTI 데이터 세트로의 DIGITS 개체 탐지 [자습서](https://github.com/NVIDIA/DIGITS/blob/digits-4.0/digits/extensions/data/objectDetection/README.md)를 따라야 한다.  
  
데이터 세트에 관계없이 DIGITS는 탐지 경계 레이블을 처리하기 위해 KITTI 메타 데이터 형식을 사용한다. 이것들은 이미지 파일 이름에 해당하는 프레임 번호가 있는 텍스트 파일로 구성되며 다음과 같은 내용을 포함한다.
######
    dog 0 0 0 528.63 315.22 569.09 354.18 0 0 0 0 0 0 0
    sheep 0 0 0 235.28 300.59 270.52 346.55 0 0 0 0 0 0 0
  
DIGITS가 사용하는 폴더 구조 및 KITTI 레이블 형식에 대해 좀더 자세히 읽어보라.([참조](https://github.com/NVIDIA/DIGITS/blob/digits-4.0/digits/extensions/data/objectDetection/README.md))

### 3.2 Downloading the Detection Dataset
[MS-COCO](http://mscoco.org/) 데이터 세트를 사용하여 카메라 피드에 있는 일상적인 물체의 위치를 ​​탐지하는 모델을 학습하고 배치하는 방법에 대해 알아본다. MS-COCO 객체 클래스를 KITTI 형식으로 변환하는 방법은 [coco2kitti.py](https://github.com/dusty-nv/jetson-inference/blob/master/tools/coco2kitti.py) 스크립트를 참조한다. 일단 DIGITS 폴더 구조에 들어가면 DIGITS에서 데이터 세트로 가져올 수 있다. DIGITS / KITTI 형식으로 사전 처리된 MS-COCO의 일부 예제 클래스는 편의를 위해 제공된다.  
  
DIGITS 서버의 터미널에서 DIGITS / KITTI 형식의 샘플 MS-COCO 클래스들을 다운로드하고 추출한다:  
##### 
    $ wget --no-check-certificate https://nvidia.box.com/shared/static/tdrvaw3fd2cwst2zu2jsi0u43vzk8ecu.gz -O coco.tar.gz
    
    HTTP request sent, awaiting response... 200 OK
    Length: 5140413391 (4.5G) [application/octet-stream]
    Saving to: ‘coco.tar.gz’
    
    coco 100%[======================================>]   4.5G  3.33MB/s    in 28m 22s 
    
    2017-04-17 10:41:19 (2.5 MB/s) - ‘coco.tar.gz’ saved [5140413391/5140413391]

    $ tar -xzvf coco.tar.gz 

학습데이터에 DIGITS 형식의 비행기, 병, 의자 및 개 클래스들이 포함되어 있다. [coco2kitti.py](https://github.com/dusty-nv/jetson-inference/blob/master/tools/coco2kitti.py)는 다른 클래스들을 변환하는 데 사용할 수 있다. 

### 3.3 Importing the Detection Dataset into DIGITS
브라우저를 DIGITS 서버 인스턴스로 이동하고 데이터 세트 탭을 드롭 다운하여 새로운 탐지 데이터 세트를 만들도록 선택한다.  
<img src="https://github.com/dusty-nv/jetson-inference/raw/master/docs/images/detectnet-digits-new-dataset-menu.png" width="40%"></img>
  
양식 필드에서 aerial 데이터 세트를 추출한 위치 아래의 이미지 및 레이블 폴더에 대해 다음 옵션과 경로를 지정한다.  
* Training image folder: coco/train/images/dog
* Training label folder: coco/train/labels/dog
* Validation image folder: coco/val/images/dog
* Validation label folder: coco/val/labels/dog
* Pad image (Width x Height): 640 x 640
* Custom classes: dontcare, dog
* Group Name: MS-COCO
* Dataset Name: coco-dog
![](https://github.com/dusty-nv/jetson-inference/raw/master/docs/images/detectnet-digits-new-dataset-dog.png)
선택한 데이터 세트의 이름을 지정하고 페이지 아래쪽에 있는 Create 버튼을 클릭하여 imorting 작업을 시작한다.  

### 3.4 Creating DetectNet Model with DIGITS
데이터 importing 작업이 완료되면 DIGITS 홈 화면으로 돌아가서 Model 탭을 선택하고 드롭 다운에서 새 탐지 모델을 생성하도록 선택한다.  
<img src="https://github.com/dusty-nv/jetson-inference/raw/master/docs/images/detectnet-digits-new-model-menu.png" width="40%"></img>

양식에서 다음 설정을 지정하십시오.
* Select Dataset: coco-dog
* Training epochs: 100
* Subtract Mean: none
* Solver Type: Adam
* Base learning rate: 2.5e-05
* Select Show advanced learning options
  * Policy: Exponential Decay
  * Gamma: 0.99

### 3.5 DetectNet 배치 크기 선택
DetectNet의 네트워크 기본 배치 크기 인 10은 학습 중 최대 12GB GPU 메모리를 소모한다. 그러나 Batch Accumulation 필드를 사용하면 12GB 미만의 메모리로 GPU에서 DetectNet을 학습할 수 있다. DIGITS 서버에서 사용 가능한 GPU 메모리 양에 따라 아래 표를 참조하라.
 
  | GPU Memory       | Batch Size     | Batch Accumulation     |
  | :-------------: | :----------: | :-----------: |
  |  4GB | 2   | 5   |
  | 8GB   | 5 | 2  | 
  |12GB or larger | [network defaults] (10) | Leave blank (1)|

12GB 이상의 메모리가 있는 카드로 학습하는 경우 Batch Size를 기본값으로 두고 Batch Accumulation을 공백으로 두고, 메모리가 적은 GPU의 경우 위의 설정을 사용하라.

### 3.6 Specifying the DetectNet Prototxt
네트워크 영역에서 Custom Network 탭을 선택한 다음 [detectnet.prototxt](https://github.com/dusty-nv/jetson-inference/blob/master/data/networks/detectnet.prototxt)의 내용을 복사 / 붙여 넣기하라.  
<img src="https://github.com/dusty-nv/jetson-inference/raw/master/docs/images/detectnet-digits-custom-network.jpg" width="40%"></img>

DetectNet prototxt는 repo의 [data/networks/detectnet.prototxt](https://github.com/dusty-nv/jetson-inference/blob/master/data/networks/detectnet.prototxt)에 있다.  

### 3.7 사전 훈련된 Googlenet으로 모델 학습하기
DetectNet은 Googlenet에서 파생되므로 Googlenet의 사전 훈련 된 가중치를 사용하는 것이 강력하게 권장되므로 학습속도를 높이고 학습을 크게 안정시키는 데 도움이 된다. 여기에서 Googlenet 모델을 다운로드하거나 DIGITS 서버에서 다음 명령을 실행하라.  
######  
    wget http://dl.caffe.berkeleyvision.org/bvlc_googlenet.caffemodel

그런 다음 Pretrained Model 필드에서 Googlenet에 대한 경로를 지정한다.  
학습할 GPU를 선택하고 모델의 이름과 그룹을 설정한다.  
* Group Name MS-COCO
* Model Name DetectNet-COCO-Dog

마지막으로, 아래쪽에 있는 create 버튼을 클릭하여 학습을 시작한다.  
<img src="https://github.com/dusty-nv/jetson-inference/raw/master/docs/images/detectnet-digits-new-model-dog.png" width="40%"></img>

### 3.8 DIGITS에서 DetectNet 모델 추론 테스트
mAP (Mean Average Precision) 플롯이 증가하기 시작할 때까지 50 epochs 정도의 훈련을 잠시동안 실행하라.
