FROM ros:jazzy
RUN apt-get update && apt-get install -y \
    ros-jazzy-demo-nodes-py \
    ros-jazzy-foxglove-bridge \
    ros-jazzy-robot-localization \
    python3-pip \
 && rm -rf /var/lib/apt/lists/*
RUN echo "source /opt/ros/jazzy/setup.bash" >> /root/.bashrc
WORKDIR /ws
