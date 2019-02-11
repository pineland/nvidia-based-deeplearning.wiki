* 참고 : [Nvidia의 two days to a demo](https://developer.nvidia.com/embedded/twodaystoademo)
## 1. 시스템 설정
### 1.1 nvidia graphic driver (재)설정 : [참고](https://github.com/pineland/nvidia-based-deeplearning/wiki/1.-nvidia-graphic-driver-(%EC%9E%AC)%EC%84%A4%EC%B9%98)
### 1.2 Host PC에 jetpack 설치
#### 1.2.1 jetson board 종류를 고려하여 jetpack 모듈을 [jetpack|NVIDIA Developer](https://developer.nvidia.com/embedded/jetpack)에서 다운로드
&nbsp;&nbsp;&nbsp;여기에서는 jetson TX2 보드를 취급할 것이기 때문에 jetpack 3.3을 다운로드 받는다.
#### 1.2.2 Jetpack 모듈 설치
    $ cd <directory where you downloaded JetPack>
    $ chmod +x JetPack-L4T-<version>-linux-x64.run
    $ ./JetPack-L4T-<version>-linux-x64.run
* [jetpack 설치가이드](https://docs.nvidia.com/jetson/jetpack/index.html#jetpack/4.1.1/install.htm%3FTocPath%3D_____3)에 따라서 설치한다.
* 마지막에 jetson TX2에 ip를 부여하는 부분에서 jetson TX2가 인터넷에 연결되어야 되어야 한다.