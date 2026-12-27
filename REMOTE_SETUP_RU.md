# Задание удалённому агенту • Offroad-Nav, Isaac Sim 5.1.0 и ROS 2 Jazzy

Подготовь удалённую рабочую станцию и проверь LiDAR-режим на оригинальной сцене easy. Выполни доступные шаги самостоятельно. Верни владельцу отчёт и пути к логам. Все команды ниже предназначены для Bash на **удалённом ПК**. Симулятор, ROS и RViz при первой проверке работают на одной машине.

## 1. Зафиксируй исходное состояние

Прочитай действующие AGENTS.md и имеющийся OFFROAD_NAV_WORKLOG.md. Веди отдельный журнал в каталоге прогона. Для каждого этапа запиши время, команды, версии, результат, ошибки и исправления. Исключи секреты. Не изменяй исходный репозиторий Offroad-Nav, чужие рабочие файлы и глобальный .bashrc. Не принимай лицензию за владельца. Смену драйвера и перезагрузку согласуй с ним, чтобы сохранить удалённый доступ.

```bash
export RUN="$HOME/offroad_reports/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN"
echo "$RUN"
touch "$RUN/OFFROAD_NAV_WORKLOG.md"
{
  date -Is
  cat /etc/os-release
  uname -m
  free -h
  df -h "$HOME" /tmp
  locale charmap
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
  printf 'DISPLAY=%s WAYLAND_DISPLAY=%s\n' "$DISPLAY" "$WAYLAND_DISPLAY"
} 2>&1 | tee "$RUN/host.log"
```

Сверь GPU, RT-ядра, VRAM, RAM, драйвер и диск с [требованиями NVIDIA 5.1](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html). Предусмотри место для архива, распаковки, кэшей и записи данных. Эта процедура рассчитана на Ubuntu 24.04 x86_64, UTF-8 и графическую сессию на GPU. При несовпадении ОС не подключай репозитории другой версии. Если доступен только SSH, выполни подготовку и тесты ROS, проверь доступность графического сеанса для конвертера и RViz. Отдельный CUDA Toolkit для этой сборки не требуется.

## 2. Получи рабочую копию

```bash
sudo apt update
sudo apt install git curl unzip build-essential cmake python3-numpy
export REPO="$HOME/Offroad-Nav-ROS2"
git clone --branch migration/jazzy-lidar https://github.com/nemakemake/Offroad-Nav-ROS2.git "$REPO"
cd "$REPO"
git status -sb
git rev-parse HEAD | tee "$RUN/commit.txt"
git merge-base --is-ancestor 320bc56ab26d7ddb14a961791b476a22baa50faf HEAD
ls -lh assets/{barakuda,easy,medium,hard}.usd
```

Если каталог уже есть, пропусти clone, проверь origin, ветку и локальные изменения. Для нужной версии используй отдельную копию при расхождении. Проверка предка должна вернуть 0. Прочитай scripts/ISAAC51.md и ros2_ws/README.md. В исходниках рядом лежит ROS 1, собирай только ros2_ws. Не копируй build, install или .deps с ноутбука.

## 3. Установи и проверь ROS

Если пакет ros-jazzy-desktop отсутствует в apt-cache policy, выполни раздел настройки источников из [ROS Jazzy для Ubuntu Noble](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html), включая Universe и ros2-apt-source. Проверь доступность пакетов после apt update. Не смешивай несколько дистрибутивов ROS.

```bash
sudo apt update
sudo apt install ros-jazzy-desktop ros-dev-tools ros-jazzy-navigation2 \
  ros-jazzy-nav2-bringup ros-jazzy-xacro ros-jazzy-rmw-fastrtps-cpp \
  ros-jazzy-mbf-simple-nav ros-jazzy-libg2o ros-jazzy-sensor-msgs-py \
  ros-jazzy-rosbag2 libsuitesparse-dev libboost-thread-dev libyaml-cpp-dev \
  libeigen3-dev pybind11-dev python3-dev python3-scipy python3-yaml
cd "$REPO"
set -o pipefail
scripts/isaac51.sh build 2>&1 | tee "$RUN/build.log"
```

При ошибке останови зависимые шаги. Для подробностей выполни в каталоге ros2_ws после source /opt/ros/jazzy/setup.bash команду colcon test-result --verbose. Сохрани число тестов, ошибок и пропусков. Проверь диагностику синтетическими сообщениями в свободном домене до старта симулятора.

```bash
(
  source /opt/ros/jazzy/setup.bash
  export ROS_DOMAIN_ID=96 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
  export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
  python3 scripts/verify_bridge51.py
) 2>&1 | tee "$RUN/synthetic.log"
```

## 4. Подготовь Isaac Sim

Используй уже установленную standalone 5.1.0 или скачай [Linux x86_64 5.1.0](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/download.html) по [инструкции NVIDIA](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_workstation.html). Для новой установки в свободный каталог выполни один раз

```bash
export ISAAC_SIM_PATH="$HOME/isaacsim-5.1.0"
mkdir "$ISAAC_SIM_PATH" &&
  unzip "$HOME/Downloads/isaac-sim-standalone-5.1.0-linux-x86_64.zip" -d "$ISAAC_SIM_PATH" &&
  (cd "$ISAAC_SIM_PATH" && ./post_install.sh)
```

Проверь версию и файлы. Запускай Kit обычным пользователем в чистой графической сессии без Conda, venv и системного ROS. Скрипт сам подключает [встроенные библиотеки Jazzy](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_ros.html). Проверь оборудование через Compatibility Checker из установки, сохрани результат. При первом запуске дождись компиляции шейдеров.

```bash
cd "$ISAAC_SIM_PATH"
head -1 VERSION
test -x python.sh && test -d exts/isaacsim.ros2.bridge/jazzy/lib &&
  test -f tools/isaacsim.sensors.rtx/convert_lidar_json_to_usda.py
./isaac-sim.compatibility_check.sh
```

## 5. Запусти easy

В каждом новом терминале восстанови RUN по пути из шага 1, REPO и при необходимости ISAAC_SIM_PATH. Используй свободный домен без подключённого оборудования. В обоих терминалах выполни

```bash
cd "$REPO" || exit 1
: "${RUN:?Укажи каталог текущего прогона}"
export ROS_DOMAIN_ID=51 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
set -o pipefail
```

**Терминал A, Kit.** Выполняй по порядку, продолжай только при коде 0. При повторном запуске сохрани предыдущие сгенерированные файлы, проверь время создания нового профиля. Не подменяй RTX тестовым примом.

```bash
scripts/isaac51.sh profile 2>&1 | tee "$RUN/profile.log"
scripts/isaac51.sh convert 2>&1 | tee "$RUN/convert.log"
ls -lh .isaac51/osdome_singleshot_datasheet_spec.{json,usd}
scripts/isaac51.sh sim --scene easy --gui 2>&1 | tee "$RUN/kit.log"
```

Проверь предупреждения о пропущенных параметрах OSDome, три строки USD OK и начало Play. Оставь процесс запущенным. Без --gui доступен headless-режим симулятора после конвертации. Камеры ROS отключены намеренно.

**Терминал B, ROS.** Дождись Play. Проверка сама ничего не публикует.

```bash
scripts/isaac51.sh check --timeout 90 --output "$RUN/check.json" 2>&1 | tee "$RUN/check.log" &&
  scripts/isaac51.sh nav scene:=easy rviz:=true 2>&1 | tee "$RUN/nav.log"
```

Успех требует passed=true и шесть положительных проверок. При сбое в отдельном ROS-терминале с тем же доменом выполни source /opt/ros/jazzy/setup.bash, затем ros2 topic list -t и ros2 topic info -v для проблемного топика.

| Поле | Что проверить |
|---|---|
| clock | Идёт /clock, сцена воспроизводится, Bridge загружен |
| odometry | /imu/odometry связывает odom и base_link |
| imu | /ouster/imu использует os_imu |
| points | /ouster/points в os_sensor, растут метки времени, минимум 100 валидных ненулевых точек XYZ |
| tf | Из odom доступны base_link и os_sensor на момент скана |
| cmd_subscriber | На /cmd_vel есть подписчик geometry_msgs/msg/Twist |

Проверь в RViz с Fixed Frame odom совмещение облака с роботом, обновление /terrain_map и отсутствие постоянных ошибок TF. Не посылай цель или скорость в рамках настройки. Останови свои процессы через Ctrl+C сначала в B, затем в A. Не меняй пороги тестов для получения успешного отчёта.

### Отдельная проверка при сбое конвертера NVIDIA

Готовый профиль запускается командой `scripts/isaac51.sh sim assets/profiles/osdome_cpu.usd --scene easy`. В готовом профиле channelId идёт от 1 до 65536. Для контрольного опыта после profile выполни `scripts/isaac51.sh convert-cpu --original-channels` и передай в sim файл `.isaac51/osdome_original.usd`. Для автономной генерации профиля следуй разделу Offline OSDome в [scripts/ISAAC51.md](scripts/ISAAC51.md). После convert-cpu передай путь явно через `scripts/isaac51.sh sim .isaac51/osdome_cpu.usd --scene easy`. Зафиксируй SHA-256 профиля и версию драйвера. Запуск симуляции по-прежнему требует RTX.

## 6. Передай результат

Верни владельцу путь RUN, журнал, SHA, ОС, GPU, драйвер, версии ROS и Kit, путь установки, результаты сборки и тестов, check.json, логи и снимок RViz при наличии GUI. Укажи, что реально проверено, где остановился, первую существенную ошибку и команду повторного запуска. Если была только синтетика, пометь интеграцию как непроверенную. Проверка подписчика не доказывает движение, торможение или объезд. Эти испытания проводятся отдельно. Не публикуй логи и данные машины в Git.
