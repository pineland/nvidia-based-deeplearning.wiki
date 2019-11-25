* 참고 : [Nvidia의 two days to a demo](https://developer.nvidia.com/embedded/twodaystoademo)

## 1. 시스템 개요
라이브 카메라 피드에서 스트리밍하고 디스크에서 이미지를 처리하는 예제가 제공됩니다. 관련 문서에 대해서는 [ Deep Vision API Reference Specification](https://rawgit.com/dusty-nv/jetson-inference/master/docs/html/index.html)을 참조하십시오.
* DIGITS & MS-COCO 학습 데이터 세트를 사용하여 [Object Detection 설명 가이드](https://github.com/dusty-nv/jetson-inference#locating-object-coordinates-using-detectnet)를 본다.
* 무인 항공기 데이터 세트가 포함 된 [Image Segmentation](https://github.com/dusty-nv/jetson-inference#image-segmentation-with-segnet) 모델 및 학습 안내서를 본다.  
* DIGITS 및 ImageNet ILSVRC12 데이터 세트로 [Image Recognition](https://github.com/dusty-nv/jetson-inference#re-training-the-network-with-digits) 학습 안내서를 본다.
* 다음 GitHub 튜토리얼 인 [Deep Reinforcement Learning in Robotics](http://github.com/dusty-nv/jetson-reinforcement)을 확인한다. 
## 2. 목차
* DIGITS Workflow
* System Setup
* Building from Source on Jetson
* Classifying Images with ImageNet  
&nbsp;&nbsp;&nbsp;&nbsp;- Using the Console Program on Jetson  
&nbsp;&nbsp;&nbsp;&nbsp;- Running the Live Camera Recognition Demo  
&nbsp;&nbsp;&nbsp;&nbsp;- Re-training the Network with DIGITS  
&nbsp;&nbsp;&nbsp;&nbsp;- Downloading Image Recognition Dataset  
&nbsp;&nbsp;&nbsp;&nbsp;- Customizing the Object Classes  
&nbsp;&nbsp;&nbsp;&nbsp;- Importing Classification Dataset into DIGITS  
&nbsp;&nbsp;&nbsp;&nbsp;- Creating Image Classification Model with DIGITS  
&nbsp;&nbsp;&nbsp;&nbsp;- Testing Classification Model in DIGITS  
&nbsp;&nbsp;&nbsp;&nbsp;- Downloading Model Snapshot to Jetson  
&nbsp;&nbsp;&nbsp;&nbsp;- Loading Custom Models on Jetson  
* Locating Object Coordinates using DetectNet  
&nbsp;&nbsp;&nbsp;&nbsp;- Detection Data Formatting in DIGITS  
&nbsp;&nbsp;&nbsp;&nbsp;- Downloading the Detection Dataset  
&nbsp;&nbsp;&nbsp;&nbsp;- Importing the Detection Dataset into DIGITS  
&nbsp;&nbsp;&nbsp;&nbsp;- Creating DetectNet Model with DIGITS  
&nbsp;&nbsp;&nbsp;&nbsp;- Testing DetectNet Model Inference in DIGITS  
&nbsp;&nbsp;&nbsp;&nbsp;- Downloading the Model Snapshot to Jetson  
&nbsp;&nbsp;&nbsp;&nbsp;- DetectNet Patches for TensorRT  
&nbsp;&nbsp;&nbsp;&nbsp;- Processing Images from the Command Line on Jetson  
&nbsp;&nbsp;&nbsp;&nbsp;- Multi-class Object Detection Models  
&nbsp;&nbsp;&nbsp;&nbsp;- Running the Live Camera Detection Demo on Jetson  
* Image Segmentation with SegNet  
&nbsp;&nbsp;&nbsp;&nbsp;- Downloading Aerial Drone Dataset  
&nbsp;&nbsp;&nbsp;&nbsp;- Importing the Aerial Dataset into DIGITS  
&nbsp;&nbsp;&nbsp;&nbsp;- Generating Pretrained FCN-Alexnet  
&nbsp;&nbsp;&nbsp;&nbsp;- Training FCN-Alexnet with DIGITS  
&nbsp;&nbsp;&nbsp;&nbsp;- Testing Inference Model in DIGITS  
&nbsp;&nbsp;&nbsp;&nbsp;- FCN-Alexnet Patches for TensorRT  
&nbsp;&nbsp;&nbsp;&nbsp;- Running Segmentation Models on Jetson 
 
## 3. 권장 시스템 사양
* Training GPU: Maxwell, Pascal, or Volta-based GPU (ideally with at least 6GB video memory)  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;optionally, AWS P2/P3 instance or Microsoft Azure N-series  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Ubuntu 14.04 x86_64 or Ubuntu 16.04 x86_64.  

* Deployment: Jetson Xavier Developer Kit with JetPack 4.0 or newer (Ubuntu 18.04 aarch64).  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Jetson TX2 Developer Kit with JetPack 3.0 or newer (Ubuntu 16.04 aarch64).  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Jetson TX1 Developer Kit with JetPack 2.3 or newer (Ubuntu 16.04 aarch64).  

## 4. DIGITS 워크플로우
* [DIGITS](https://github.com/dusty-nv/jetson-inference/blob/master/docs/deep-learning.md)는 NVIDIA에서 만든 누구나 쉽게 GPU 가속으로 네트워크를 시작하고 대화식으로 학습할 수 있는 [오픈소스 웹프로그램](https://github.com/NVIDIA/DIGITS)이다.
* DIGITS를 포함한 NVIDIA의 DNN tools를 사용하면 쉽게 DNN을 학습하고 고성능으로 현장에 배포 할 수 있다. [[참고](https://github.com/NVIDIA/DIGITS/blob/master/docs/GettingStarted.md)]  
![](https://github.com/dusty-nv/jetson-inference/blob/master/docs/deep-learning.md)  
* discrete GPU는 일반적으로 서버, PC 또는 노트북에서 DIGITS 학습을 위해 사용되며 Jetson 및 통합 GPU는 임베디드 폼 팩터에서 사용된다.  
* NVIDIA DIGITS는 클라우드나 PC 내의 annoted dataset에서 네트워크 모델을 대화식으로 학습하는 데 사용되는 반면, TensorRT 및 Jetson은 현장에서 runtime inference을 배포하는 데 사용된다.
* TensorRT는 두 배 이상의 DNN inference에 그래프 최적화 및 half-precision FP16 support을 사용한다. DIGITS와 TensorRT는 함께 advanced AI와 Perception을 구현할 수있는 심층 신경 네트워크를 개발하고 배포하기위한 효과적인 워크 플로를 형성한다.  
![](https://camo.githubusercontent.com/57a2ca73c2cd3461b39b4abe48582d7aa579a928/68747470733a2f2f61373061643264313639393638323065363238352d33633331353436323937363334336439303364356233613033623639303732642e73736c2e6366322e7261636b63646e2e636f6d2f3930626465316638356139353231353762393134663735613966383733396332)  

## 5. 시스템 설정
시스템 설정하는 과정마다 가능한 [NVIDIA GPU Cloud (NGC)](https://www.nvidia.com/en-us/gpu-cloud/) 또는 [nvidia-docker](https://github.com/NVIDIA/nvidia-docker)를 사용하면 편리하다. 이 방법들은 호스트에서 드라이버 및 기계 학습 프레임 워크의 설치를 자동화해준다. NGC를 사용하여 Docker 이미지를 로컬로 배포하거나 AWS 또는 Azure N 시리즈와 같은 클라우드 제공 업체에 원격으로 배포 할 수 있다.  
  
먼저 필수 OS 및 도구로 호스트 PC를 설정하고 구성한다.  
  
### 5.1. Ubuntu 16.04 설치 및 nvidia graphic driver 설정
#### 5.1.1 Ubuntu 16.04 설치
[Ubuntu 16.04 다운로드 사이트](http://releases.ubuntu.com/16.04/ubuntu-16.04.2-desktop-amd64.iso)에서 다운로드 및 설치한다.
#### 5.1.2 nvidia graphic driver (재)설정 : [참고](https://github.com/pineland/nvidia-based-deeplearning/wiki/1.-nvidia-graphic-driver-(%EC%9E%AC)%EC%84%A4%EC%B9%98)
* nvidia-driver 버전을 CUDA와 cuDNN과 맞춰서 선택하여 설치를 한다. 여기에서는 384 설치한다.

### 5.2. Host PC에 jetpack 설치 및 Target 보드(jetson TX2)에 모듈 심기(Flashing)
#### 5.2.1 jetson board 종류를 고려하여 jetpack 모듈을 [[jetpack|NVIDIA Developer]](https://developer.nvidia.com/embedded/jetpack)에서 다운로드
&nbsp;&nbsp;&nbsp;여기에서는 jetson TX2 보드를 취급할 것이기 때문에 jetpack 3.3을 다운로드 받는다.
#### 5.2.2 Jetpack 모듈 설치
    $ cd <directory where you downloaded JetPack>
    $ chmod +x JetPack-L4T-<version>-linux-x64.run
    $ ./JetPack-L4T-<version>-linux-x64.run
* [<jetpack 설치가이드>](https://docs.nvidia.com/jetson/jetpack/index.html#jetpack/4.1.1/install.htm%3FTocPath%3D_____3)에 따라서 설치한다.
#### 5.2.3 Target 보드(jetson TX2)에 flashing
* 위에서 jetpack 설치를 따라하면 target 보드와 usb cable 연결한 상태에서 상호간에 시스템 설정을 하면 target에 flash하게 된다.  
※ <주의> 마지막에 jetson TX2에 ip를 부여하는 부분에서 jetson TX2가 인터넷에 연결되어야 되어야 한다.

### 5.3. DIGITS 설치
#### (옵션1) 5.3.1 nvidia-docker를 이용한 DIGITS 설치
이 방법은 DIGITS docker 이미지를 다운로드 받아 실행하는 것이다.
##### 5.3.1.1 docker 설치 : [참조](https://github.com/pineland/pineland.github.com/wiki/2.-docker-%EC%84%A4%EC%B9%98)
##### 5.3.1.2 nvidia-docker를 이용한 DIGITS 설치 : [참조](https://github.com/pineland/nvidia-based-deeplearning/wiki/3.1-docker%EB%A5%BC-%EC%9D%B4%EC%9A%A9%ED%95%9C-DIGITS-%ED%99%9C%EC%9A%A9%EB%B0%A9%EB%B2%95)
#### (옵션2) 5.3.2 Native하게 DIGITS 설치 : [참조](https://github.com/dusty-nv/jetson-inference#locating-object-coordinates-using-detectnet)
이 방법은 CUDA, cuDNN과 NVcaffe를 일일이 manaully 설치하고 나서 DIGITS를 설치하는 것이다.

### (옵션) 5.4. Target 보드(jetson) 상에서 소스 빌드하기
#### 5.4.1 레포지토리 복제(clone)
##### 5.4.1.1 레포지토리를 복제하기 위한 특정 폴더로 이동
    $ 
##### 5.4.1.2 git와 cmake가 설치되어 있는지 확인
    $ sudo apt-get install git cmake
##### 5.4.1.3 복제
    $ git clone https://github.com/dusty-nv/jetson-inference
    $ cd jetson-inference
    $ git submodule update --init
#### 5.4.2 Cmake로 환경설정
    $ mkdir build
    $ cd build
    $ cmake ../
cmake가 실행되면 특별한 사전 설치 스크립트 (CMakePreBuild.sh)가 실행되고 모든 종속성이 자동으로 설치된다.
#### 5.4.3 프로젝트 컴파일
    $ cd jetson-inference/build   	# omit if pwd is already /build from above
    $ make
##### 아키텍처에 따라 패키지는 다음 디렉토리 구조로 armhf 또는 aarch64로 빌드된다.
    |-build
       \aarch64		    (64-bit)
          \bin			where the sample binaries are built to
          \include		where the headers reside
          \lib			where the libraries are build to
       \armhf           (32-bit)
          \bin			where the sample binaries are built to
          \include		where the headers reside
          \lib			where the libraries are build to
aarch64/bin에 실행파일, aarch64/include에 헤더파일, aarch64/lib에 라이브러리 파일이 있다.  