{
  lib,
  stdenv,
  callPackage,
  applyPatches,
  fetchzip,
  cmake,
  ninja,
  pkg-config,
  gitMinimal,
  makeWrapper,
  copyDesktopItems,
  wayland-scanner,
  wayland,
  wayland-protocols,
  libxkbcommon,
  libdecor,
  libffi,
  libx11,
  libxcursor,
  libxrandr,
  libxinerama,
  libxi,
  libxext,
  libGL,
  vulkan-headers,
  vulkan-loader,
  curl,
  cacert,
  ffmpeg,
  xdg-utils,
  zenity,
  makeDesktopItem,
}:

let
  slang = callPackage ./slang.nix { };
  # FETCHCONTENT_SOURCE_DIR_GLFW bypasses CMake's patch step.
  glfw = applyPatches {
    name = "glfw-3.5.1";
    src = fetchzip {
      url = "https://github.com/glfw/glfw/archive/refs/tags/3.5.1.tar.gz";
      hash = "sha256-Vwi7MbzrQmcsENez987/Ju7H0pz0tSV6YC0DqwGeQ+w=";
    };
    patches = [ ../cmake/patches/glfw-wayland-pointer-removal.patch ];
  };
  imgui = fetchzip {
    url = "https://github.com/ocornut/imgui/archive/refs/tags/v1.92.8.tar.gz";
    hash = "sha256-NaSgDE5QEEMrsgYOCAPx5d0XvCIQ9T+ciAKfLFhlmzw=";
  };
  runtimeLibraries = [
    libGL
    vulkan-loader
    wayland
    libxkbcommon
    libdecor
    libx11
    libxcursor
    libxrandr
    libxinerama
    libxi
    libxext
  ];
in
stdenv.mkDerivation {
  pname = "spirula-studio";
  version = lib.head (
    builtins.match ".*set\\(SS_VERSION \"([^\"]+)\"\\).*" (builtins.readFile ../cmake/SsOptions.cmake)
  );

  src = lib.cleanSourceWith {
    src = ../.;
    filter =
      path: type:
      lib.cleanSourceFilter path type
      && !(
        type == "directory"
        && (
          lib.hasPrefix "build_" (baseNameOf path)
          || lib.hasPrefix "build-" (baseNameOf path)
          || builtins.elem (baseNameOf path) [
            "build"
            "outputs"
            "parity_refs"
          ]
        )
      );
  };

  nativeBuildInputs = [
    cmake
    ninja
    pkg-config
    gitMinimal
    makeWrapper
    copyDesktopItems
    wayland-scanner
    slang
  ];
  buildInputs = runtimeLibraries ++ [
    wayland-protocols
    vulkan-headers
    libffi
  ];

  dontUseCmakeConfigure = true;
  dontUseNinjaBuild = true;
  dontUseNinjaInstall = true;

  postPatch = ''
    # Keep the dev script's RAM limit and also respect Nix's job allocation.
    substituteInPlace build_develop.bash \
      --replace-fail 'CPU_CORES=$(nproc)' 'CPU_CORES=''${NIX_BUILD_CORES:-1}' \
      --replace-fail 'cmake --build "$build_dir" -j' 'cmake --build "$build_dir" --target spirula -j'

    # Use the no-op implementation so the packaged launcher always runs the wrapper.
    substituteInPlace src/app/gui/DesktopEntry.cpp \
      --replace-fail '#if !defined(_WIN32) && !defined(__APPLE__)' '#if 0'

    # Bound the window radius for GCC's array bounds check with -fno-strict-overflow.
    substituteInPlace src/sfm/slam/Klt.cpp \
      --replace-fail 'std::min(opt.radius, kMaxRadius)' 'std::clamp(opt.radius, 0, kMaxRadius)'

    # GCC 16 diagnoses the unused coefficient counter.
    substituteInPlace src/checkpoint/SplatGlb.cpp \
      --replace-fail 'int l = 1, k = 0; l <= c.sh_degree' 'int l = 1; l <= c.sh_degree' \
      --replace-fail 'm <= 2 * l; ++m, ++k' 'm <= 2 * l; ++m'

    # The dev script's source checks use Git even for an unpacked source archive.
    git init -q
    git add .
    git -c user.name=Nix -c user.email=nix@localhost \
      -c commit.gpgsign=false commit -qm 'Source snapshot'
  '';

  buildPhase = ''
    runHook preBuild
    bash build_develop.bash \
      -DSS_BACKEND=vulkan \
      -DSS_BUILD_GUI=ON \
      -DSS_BUILD_SFM=ON \
      -DSS_BUILD_SAM=ON \
      -DSS_ENABLE_PATENTED=OFF \
      -DSS_SLANGC=${slang}/bin/slangc \
      -DCMAKE_DISABLE_FIND_PACKAGE_Git=ON \
      -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
      -DFETCHCONTENT_SOURCE_DIR_GLFW=${glfw} \
      -DFETCHCONTENT_SOURCE_DIR_IMGUI=${imgui}
    runHook postBuild
  '';

  installPhase = ''
    runHook preInstall
    install -Dm755 build_vulkan/spirula "$out/bin/spirula"
    install -Dm644 assets/icon_128.png "$out/share/icons/hicolor/128x128/apps/spirula.png"
    install -Dm644 LICENSE "$out/share/licenses/spirula-studio/LICENSE"
    runHook postInstall
  '';

  postFixup = ''
    wrapProgram "$out/bin/spirula" \
      --prefix PATH : ${
        lib.makeBinPath [
          curl
          ffmpeg
          xdg-utils
          zenity
        ]
      } \
      --prefix LD_LIBRARY_PATH : ${lib.makeLibraryPath runtimeLibraries} \
      --set-default SSL_CERT_FILE ${cacert}/etc/ssl/certs/ca-bundle.crt
  '';

  desktopItems = [
    (makeDesktopItem {
      name = "spirula-studio";
      desktopName = "Spirula Studio";
      comment = "Train and edit 3D Gaussian Splatting models";
      exec = "spirula %F";
      icon = "spirula";
      startupWMClass = "spirula-studio";
      categories = [
        "Graphics"
        "3DGraphics"
      ];
      terminal = false;
    })
  ];

  meta = {
    description = "Native 3D Gaussian Splatting trainer, viewer and reconstruction tools";
    homepage = "https://github.com/harry7557558/spirula-studio";
    license = lib.licenses.gpl3Only;
    platforms = [
      "x86_64-linux"
      "aarch64-linux"
    ];
    mainProgram = "spirula";
  };
}
