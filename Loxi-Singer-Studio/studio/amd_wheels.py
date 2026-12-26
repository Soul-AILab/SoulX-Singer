"""AMD Windows x64 archives for CPython 3.12, including architecture-specific kernels.

Files from https://stable.repo.amd.com/rocm/whl-next/ . Pin local SHA-256
digests because AMD's simple index does not publish them in the links.
"""

from . import windows_amd

TORCH = "2.14.0+rocm10.1.0"
VISION = "0.29.0a0+rocm10.1.0"
AUDIO = "2.11.0.3+rocm10.1.0"

FILES = {
    "rocm-10.1.0.tar.gz": (
        27536, "e6616e62ebd1324031681e6e59349d46ee4f143a8d8f4f901a91c35c993041fc"),
    "rocm_bootstrap-0.3.0-py3-none-any.whl": (
        30532, "62d0160ecdd86f7132dbab9aec257cb2c96327df2592b0633aa6bb56399cc095"),
    "rocm_sdk_core-10.1.0-py3-none-win_amd64.whl": (
        776978384, "b12f1c4cde14ed1cd8864006d17586c6b1e6a4e4695b9597cfe04ed7715e952f"),
    "rocm_sdk_libraries-10.1.0-py3-none-win_amd64.whl": (
        118645973, "0c34bafbb4aa626cc710d8b130bb314f591194c3d79eeb5892b755ea0be06159"),
    "torch-2.14.0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        115562766, "81e26c307846267d9490ff8c7421382b954909772abb7770a16baec740f44e4b"),
    "torchaudio-2.11.0.3+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        2107595, "a6a9ba0ee21099452c259bc4815b99edb75959eceaf07dbd74bd6a5c8ac5f417"),
    "torchvision-0.29.0a0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        944909, "6ff0680fe9c8f06b7f039ab63981b44022342d638687dbaa70352e8b3e8b46a6"),
    "amd_torch_device_gfx1100-2.14.0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        50351828, "659a961e646345fe330aca0b36a1e7e84ef6f15cef2848ccdb9b3fb64bf0e401"),
    "amd_torch_device_gfx1101-2.14.0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        50317566, "aae792f079bb4bea82bebd169dc339d2b2dc2e0e60b48fd0587110dd52b64c25"),
    "amd_torch_device_gfx1102-2.14.0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        50530815, "f62179707409343b86e987e125adc61912657504b2ced0edcd9da18d3ff23260"),
    "amd_torch_device_gfx1103-2.14.0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        50488041, "dc96e5cfa28b45fccceb9cb0246dcc9606201ca8792728ebd012d7feeb62d034"),
    "amd_torch_device_gfx110x-2.14.0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        307045455, "7f48df45ea1916e311c97528acc4ce3b966482dd2095216909694400ff315942"),
    "amd_torch_device_gfx1150-2.14.0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        50110410, "1d8d4ebdcec42811496871654d64078bf2a534ae788b6a42813c78e4bb48f6dc"),
    "amd_torch_device_gfx1151-2.14.0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        49934668, "10f2ac8b70681d1fce78e8e9f0829f797dfb657747fb565b0041df16adbbb04b"),
    "amd_torch_device_gfx1152-2.14.0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        50110333, "e3d54b8396d3fce6f40b122974d077e55e652450249e8492ae795aa976b9d408"),
    "amd_torch_device_gfx1153-2.14.0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        50110321, "d7ff02e05cff01e26ed37fbb0c2caef0ba901b09231fe095acfaa53711811616"),
    "amd_torch_device_gfx115x-2.14.0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        231677461, "2875cc96a2561e5ad712a927bc800b7ecea0ca3d4afbd0507fb5fef4b1ab6470"),
    "amd_torch_device_gfx1200-2.14.0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        51008684, "1676d6a66da1fd411668518ac6d2e5a8a19bc0b5468e4758b988f5e7d9a48b82"),
    "amd_torch_device_gfx1201-2.14.0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        51083884, "d73602808095792fe420ecbf43d92331f39ae087bda76054d379b6fa1d9c0a0e"),
    "amd_torch_device_gfx12_0-2.14.0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        171974545, "99a2ea25169bd7fa73db629d1f933b9ab1a719b6a1e4c7c94011d68b2dbc8425"),
    "amd_torchvision_device_gfx1100-0.29.0a0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        139045, "a422f419831c776d612cd018553c46fdfc32a7aa89124827fd6e4c4ea53416cf"),
    "amd_torchvision_device_gfx1101-0.29.0a0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        139373, "f0b770f63fc8fb7c52d0f35a6f311fb85a7310ae4ad5a94457953227df69004f"),
    "amd_torchvision_device_gfx1102-0.29.0a0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        139259, "c33c078e739cdaacc0117181f3b767857ef2f481baeffad0c79742b53aa9b4bd"),
    "amd_torchvision_device_gfx1103-0.29.0a0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        139561, "033111a9de5e0a0ad962c26b2955ac1420baf05898aeac87a8f71d394ad87511"),
    "amd_torchvision_device_gfx1150-0.29.0a0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        135346, "f152665c1ec53546c3a0bf389d5b76d005432918bfd89512e245c61ed57acb96"),
    "amd_torchvision_device_gfx1151-0.29.0a0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        135177, "0f6b2db9b482e579eb7a89db8e41852440ce001a066494194420428fadd283cd"),
    "amd_torchvision_device_gfx1152-0.29.0a0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        135346, "8ccb50ed16fb19693c67151c6821c958b6632f0f214e577d42743b0fa8a9e13b"),
    "amd_torchvision_device_gfx1153-0.29.0a0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        135351, "565692e39225457b8426f1aa47b65fdaed912453004fcc1e6f404d4d2a0c8c04"),
    "amd_torchvision_device_gfx1200-0.29.0a0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        130893, "dae705cb0be7a2ef5c3e0bc1bb43ba29316ed00b507533de3c219ba77ce14f05"),
    "amd_torchvision_device_gfx1201-0.29.0a0+rocm10.1.0-cp312-cp312-win_amd64.whl": (
        130889, "c78cf9868b1ee15ff344b3d5804333083d6be20802f76cf9c66837df2d1191cb"),
    "rocm_sdk_device_gfx1100-10.1.0-py3-none-win_amd64.whl": (
        201201815, "89b6fc9b76c0ea8cbf437e53c5bf0cd992a2f642ec6ddd34829a94f07f89b0b0"),
    "rocm_sdk_device_gfx1101-10.1.0-py3-none-win_amd64.whl": (
        196911954, "ac33a8e1e4b23a93a28f8f5770dd7b07c40d7591db1046210be10aa53dca30d7"),
    "rocm_sdk_device_gfx1102-10.1.0-py3-none-win_amd64.whl": (
        194129369, "eef6cd62c3795517ff5c003c39c6d25c2f6f3b8340e90046d83b985f7e533de5"),
    "rocm_sdk_device_gfx1103-10.1.0-py3-none-win_amd64.whl": (
        59798288, "3a74b6a13c6efd3d282337ebdd1dd4e7021a94b0bb8de9e158572ab457e98520"),
    "rocm_sdk_device_gfx1150-10.1.0-py3-none-win_amd64.whl": (
        142761103, "d3d6062fe53ef4a8cdd1f633cf49f20639087e2382316da9fcb8af0a7d11cd04"),
    "rocm_sdk_device_gfx1151-10.1.0-py3-none-win_amd64.whl": (
        147106791, "fae4c7c597a632dbc73ad6f986c0554fce951e4d85900ff7c61102004a06fcda"),
    "rocm_sdk_device_gfx1152-10.1.0-py3-none-win_amd64.whl": (
        142655457, "8891252b987b9f954d27402c6e641be15bf0b4c77429810b29341766258f4189"),
    "rocm_sdk_device_gfx1153-10.1.0-py3-none-win_amd64.whl": (
        142815059, "4d9271f3883a3ec94ed022446f2517aafde49df28d411591ce52367f69153f1c"),
    "rocm_sdk_device_gfx1200-10.1.0-py3-none-win_amd64.whl": (
        378463821, "8b670bee24ca4fc6c13c1eb58e9c6c39929913107ce00a8661c4db9d3e39d9fa"),
    "rocm_sdk_device_gfx1201-10.1.0-py3-none-win_amd64.whl": (
        314133708, "56085e8f865b6b96c230fe8d1731074103553d0d958a31be13907d01e558fd0e"),
}


def select(targets):
    """Match AMD's torch[device-gfx...] extras, deduplicating family kernels."""
    if not targets or not windows_amd.TARGETS.issuperset(targets):
        raise ValueError("Unsupported AMD GPU")
    groups = {"gfx110": "gfx110x", "gfx115": "gfx115x", "gfx120": "gfx12_0"}
    wanted = set(targets) | {groups[arch[:-1]] for arch in targets}
    return {
        filename: meta for filename, meta in FILES.items()
        if "_device_" not in filename or filename.split("-", 1)[0].split("_device_")[1] in wanted
    }


def requirements(targets):
    extras = ",".join("device-" + arch for arch in sorted(set(targets)))
    suffix = f"[{extras}]" if extras else ""
    return [f"torch{suffix}=={TORCH}", f"torchvision{suffix}=={VISION}", f"torchaudio=={AUDIO}"]
