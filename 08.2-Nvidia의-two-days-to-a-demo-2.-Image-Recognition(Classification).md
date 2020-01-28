## 2. Classifying Images with ImageNet
* ImageNet 개체는 입력 이미지를 받아들이고 각 클래스에 대한 확률을 출력한다.
* 1,000 개의 개체를 갖고있는 ImageNet 데이터베이스에서 학습을 하면, 표준 AlexNet 및 GoogleNet 네트워크가 위 [시스템 개요 및 설정](https://github.com/pineland/nvidia-based-deeplearning/wiki/Nvidia%EC%9D%98-two-days-to-a-demo-:--1.-%EC%8B%9C%EC%8A%A4%ED%85%9C-%EA%B0%9C%EC%9A%94-%EB%B0%8F-%EC%84%A4%EC%A0%95)의 5.4(building source on jetson) 단계에서 다운로드된다.
* 여기서 imageNet을 사용하는 예제로 imagenet-console이라는 Command-line 인터페이스와 imagenet-camera 라는 라이브 카메라 프로그램을 제공한다.
### 2.1 Jetson에서 콘솔 프로그램 이용하기
앞의 [시스템 개요 및 설정](https://github.com/pineland/nvidia-based-deeplearning/wiki/Nvidia%EC%9D%98-two-days-to-a-demo-:--1.-%EC%8B%9C%EC%8A%A4%ED%85%9C-%EA%B0%9C%EC%9A%94-%EB%B0%8F-%EC%84%A4%EC%A0%95)의 5.4(building source on jetson)를 수행한 후에
###### 
    $ cd jetson-inference/build/aarch64/bin
    $ ./imagenet-console orange_0.jpg output_0.jpg          # arguments: 입력 이미지, 출력 이미지
    $ ./imagenet-console granny_smith_1.jpg output_1.jpg

### 2.2 imageNet을 사용하여 Jetson onboard Camera의 Live images 식별하기
실시간 이미지 식별 demo는 /aarch64/bin에 imagenet-camera가 있다.
###### 
    $ ./imagenet-camera googlenet           # to run using googlenet
    $ ./imagenet-camera alexnet             # to run using alexnet

### 2.3 DIGITS를 이용한 모델(네트워크) 재학습하기
* 다운로드한 기존 GoogleNet 및 AlexNet 모델은 ImageNet ILSVRC12(100G)의 1000 클래스에 대해 사전학습한 것이다.
* 새로운 개체 클래스를 인식하려면 DIGITS를 사용하여 새로운 데이터에 대해 모델을 재훈련 할 수 있다. 즉, 여러 개의 하위 클래스를 하나로 그룹화하여 기존 클래스를 다르게 구성 할 수도 있다.  
 예를 들어, 이 튜토리얼에서는 1000 개 클래스 중 230 개 클래스를 12 개 클래스로 그룹화하고 네트워크를 재교육한다.  
  
먼저 ILSVRC12 이미지를 다운로드하여 작업을 시작하거나 이미지 폴더([형식](https://github.com/NVIDIA/DIGITS/blob/master/docs/ImageFolderFormat.md))에서 자신의 데이터 세트로 대체한다.

#### 2.3.1 이미지 데이터 세트 다운로드
* dataset은 imagenet-download.py 이미지 크롤러를 사용하여 DIGITS 서버로 다운로드되며, 아래 명령어로 imagenet-download.py와 그 외 필요한 list파일들이 다운로드된다.
* 먼저 DIGITS 서버에 충분한 디스크 공간(120G 이상 추천)이 있는지 확인한 후, 데이터 세트가 저장 될 해당 컴퓨터의 디렉토리에서 다음 명령을 실행한다.
* 참고로, ILSVRC12 클래스 (100GB)를 다운로드하는데 괜찮은 연결로 하룻밤 정도 걸린다.
###### 
    $ wget --no-check-certificate https://nvidia.box.com/shared/static/gzr5iewf5aouhc5exhp3higw6lzhcysj.gz -O ilsvrc12_urls.tar.gz
    $ tar -xzvf ilsvrc12_urls.tar.gz               # ilsvrc12_urls.txt (list 파일) 생성
    $ wget https://rawgit.com/dusty-nv/jetson-inference/master/tools/imagenet-download.py
    $ python imagenet-download.py ilsvrc12_urls.txt . --jobs 100 --retry 3 --sleep 0
  
크롤러는 분류에 해당하는 하위 디렉토리로 이미지를 다운로드하는데, 각 이미지 클래스는 1000 개의 디렉토리(ILSVRC12의 각 클래스에 하나씩)가 있는 자체 디렉토리에 저장된다. 폴더는 다음과 유사한 이름 지정 체계로 구성된다.
###### 
    n01440764/
    n01443537/
    n01484850/
    n01491361/
    n01494475/
    ...
위 디렉토리 이름의 8 자리 ID 앞에 접두사가 붙은 n을 클래스의 synset ID 라고 하고, [ilsvrc12_synset_words.txt](https://github.com/dusty-nv/jetson-inference/blob/master/data/networks/ilsvrc12_synset_words.txt)에서 클래스의 이름 문자열을 조회 할 수 있다. 예를 들어, n01484850 great white shark 이다.

#### 2.3.2 객체 클래스 사용자 정의
DIGITS는 폴더의 계층구조에서 데이터를 예상하므로 그룹에 대한 디렉토리를 생성한 다음, 위에서 다운로드한 ILSVRC12의 synsets에 심볼릭 링크 할 수 있다. DIGITS는 최상위 그룹의 모든 폴더에 있는 이미지를 자동으로 결합한다. 디렉터리 구조는 아래와 유사하며 괄호 안의 값은 그룹을 구성하는 데 사용되는 클래스 수를 나타내고 괄호 안 화살표 옆에있는 값은 연결된 synset ID를 나타낸다.
###### 
    ‣ ball/  (7)
    	• baseball     (→n02799071)
    	• basketball   (→n02802426)
    	• soccer ball  (→n04254680)
    	• tennis ball  (→n04409515)
    	• ...
    ‣ bear/  (4)
    	• brown bear   (→n02132136)
    	• black bear   (→n02133161)
    	• polar bear   (→n02134084)
    	• sloth bear   (→n02134418)
    • bike/  (3)
    • bird/  (17)
    • bottle/ (7)
    • cat/  (13)
    • dog/  (122)
    • fish/   (5)
    • fruit/  (12)
    • turtle/  (5)
    • vehicle/ (14)
    • sign/  (2)

실제로 ILSVRC12에서 많은 synsets가 연결되어 있으므로 [imagenet-subset.sh](https://github.com/dusty-nv/jetson-inference/blob/master/tools/imagenet-subset.sh) 스크립트를 제공하여 디렉토리 구조를 생성하고 경로를 dataset에 제공한다. DIGITS 서버에서 아래의 명령을 실행하라.
###### 
    $ docker exec -it digits bash             # DIGITS 서버에 들어가기 위함
    root@baf763c846a3:/# wget https://rawgit.com/dusty-nv/jetson-inference/master/tools/imagenet-subset.sh
    root@baf763c846a3:/# chmod +x imagenet-subset.sh
    root@baf763c846a3:/# mkdir 12_classes
    root@baf763c846a3:/# ./imagenet-subset.sh /opt/datasets/imagenet/ilsvrc12 12_classes

이 예에서 링크는 12_classes 폴더에 작성되며 스크립트의 첫 번째 인수는 이전 단계에서 다운로드한 ILSVRC12 경로이다.

#### 2.3.3 Classification dataset를 DIGITS로 가져 오기
브라우저를 DIGITS 서버 인스턴스로 이동하고 dataset 탭의 드롭 다운에서 새로운 Classification dataset를 생성하도록 선택한다.  
<img src="https://raw.githubusercontent.com/dusty-nv/jetson-inference/master/docs/images/imagenet-digits-new-dataset-menu.png" width="30%"></img>  
  
Training images 경로를 이전 단계의 12_classes 폴더로 설정하고 다음을 수행한다.  
* % for validation: 10
* Group Name: ImageNet
* Dataset Name: ImageNet-ILSVRC12-subset
![](https://raw.githubusercontent.com/dusty-nv/jetson-inference/master/docs/images/imagenet-digits-new-dataset.png)  
  
페이지 하단의 create 버튼을 사용하여 dataset를 가져온다.(10-15분 소요)  

#### 2.3.4 DIGITS로 이미지 식별 모델 생성하기
이전 데이터 가져 오기 작업이 완료되면 DIGITS 홈 화면으로 돌아가서 Model tab을 선택하고 드롭 다운에서 새 Classification Model을 작성하도록 선택한다.  
  
<img src="https://github.com/dusty-nv/jetson-inference/raw/master/docs/images/imagenet-digits-new-model-menu.png" width="30%"></img>  
 
다음과 같이 설정한다.  
* Select Dataset: ImageNet-ILSVRC12-subset
* Subtract Mean: Pixel
* Standard Networks: GoogleNet
* Group Name: ImageNet
* Model Name: GoogleNet-ILSVRC12-subset
학습할 GPU를 선택한 후, 아래쪽에있는 Create 버튼을 클릭하여 학습을 시작한다.  
  
![](https://github.com/dusty-nv/jetson-inference/raw/master/docs/images/imagenet-digits-new-model.png)  

#### 2.3.5 DIGITS의 식별 모델 점검
학습이 30 epoches을 완료 한 후에는 학습된 모델이 다음과 같이 나타나야한다.  
  
<img src="https://github.com/dusty-nv/jetson-inference/raw/master/docs/images/imagenet-digits-model.png" width="80%"></img>  
  
이 시점에서 DIGITS의 일부 예제 이미지에 대한 새로운 모델의 추론을 테스트 해 볼 수 있다. 위의 그림과 같은 페이지에서 학습된 모델 섹션 아래로 스크롤한다. Test a Single Image 에서 시도할 이미지(예: /ilsvrc12/n02127052/n02127052_1203.jpg)를 선택한다. 
   
<img src="https://github.com/dusty-nv/jetson-inference/raw/master/docs/images/imagenet-digits-test-single-image.png" width="40%"></img>  
  
Classify One 버튼을 누르면 다음과 비슷한 페이지가 나타난다.  

<img src="https://github.com/dusty-nv/jetson-inference/raw/master/docs/images/imagenet-digits-infer-cat.png" width="70%"></img>  
이미지는 새 GoogleNet-12 모델로 분류되며 원래 GoogleNet-1000에서는 Lynx에 속한다.  
##### 2.3.6 Jetson에 모델 Snapshot 다운로드
Jetson TX1 / TX2의 브라우저에서 DIGITS 서버에 접속하여 GoogleNet-ILSVRC12-subset 모델로 이동한다. Trained Models 섹션에서 드롭 다운하여 원하는 스냅 샷(보통 가장 높은 epoch를 가진 스냅 샷)을 선택하고  Download Model 버튼을 클릭한다.
  
<img src="https://github.com/dusty-nv/jetson-inference/raw/master/docs/images/imagenet-digits-model-download.png" width="50%"></img>  
  
만일 동일한 네트워크에서 Jetson과 DIGITS 서버에 액세스 할 수 없는 경우라면, 위 단계를 사용하여 스냅 샷을 중간 시스템에 다운로드 한 다음 SCP 또는 USB 스틱을 사용하여 Jetson에 복사 할 수 있다. 그런 다음 아래와 유사한 명령으로 아카이브 압축을 푼다.  
###### 
    tar -xzvf 20170524-140310-8c0b_epoch_30.0.tar.gz
다음으로 Jetson에서 실행되는 TensorRT에 사용자 지정 스냅 샷을 로드한다.  
##### 2.3.7 Jetson에 사용자 정의 모델(Custom Model) 로드
이전에 사용했던 imagenet-console 및 imagenet-camera 프로그램도 사용자 정의 모델 스냅 샷 로드를 위한 확장 커맨드라인 매개 변수를 허용한다. 아래의 $ NET 변수를 압축 해제 된 스냅 샷 경로로 설정한다.  
###### 
    $ NET=networks/GoogleNet-ILSVRC12-subset

    $ ./imagenet-console bird_0.jpg output_0.jpg --prototxt=$NET/deploy.prototxt \
      --model=$NET/snapshot_iter_184080.caffemodel --labels=$NET/labels.txt \
      --input_blob=data --output_blob=softmax
  
이전과 같이 식별 및 정확도가 출력 이미지에 오버레이된다. 원래 네트워크의 결과와 비교할 때, 재 훈련 된 GoogleNet-12는 원래 GoogleNet-1000과 비슷한 성능을 나타낸다.
 
![](https://github.com/dusty-nv/jetson-inference/raw/master/docs/images/imagenet-tensorRT-console-bird.png) 