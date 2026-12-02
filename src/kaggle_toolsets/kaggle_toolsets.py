import os


def check_tpu():
    import os
    try:
        if ('TPU_ACCELERATOR_TYPE' in os.environ) or ('TPU_WORKER_HOSTNAMES' in os.environ) or ('TPU_PROCESS_ADDRESSES' in os.environ):
            return True
        else:
            return False
    except Exception as e:
        return False
    return False

def check_dataset(tag,dataset_name,default_path=None):
    import os
    dataset_path = f"/kaggle/input/{dataset_name}"
    dataset_path_with_tag = f"/kaggle/input/datasets/{tag}/{dataset_name}"
    if os.path.exists(dataset_path_with_tag):
        return dataset_path_with_tag
    elif os.path.exists(dataset_path):
        return dataset_path
    else:
        return default_path
    

def check_notebook(tag,notebook_name,default_path=None):
    import os
    path_with_tag = f'/kaggle/input/notebooks/{tag}/{notebook_name}'
    path = f'/kaggle/input/{notebook_name}'
    if os.path.exists(path_with_tag):
        return path_with_tag
    elif os.path.exists(path):
       return path
    return default_path

def run_command(command):
    import subprocess
    """Hàm hỗ trợ chạy lệnh shell"""
    subprocess.run(command, shell=True, check=True)




def sed_replace(file_path: str, old_str: str, new_str: str, delimiter: str = "#") -> None:
    """
    Chạy lệnh hệ thống `sed -i` qua subprocess để thay thế toàn bộ old_str thành new_str.
    """
    import subprocess
    # Escaping ký tự phân cách (delimiter) nếu nó vô tình xuất hiện trong chuỗi
    old_escaped = old_str.replace(delimiter, f"\\{delimiter}")
    new_escaped = new_str.replace(delimiter, f"\\{delimiter}")
    
    expression = f"s{delimiter}{old_escaped}{delimiter}{new_escaped}{delimiter}g"
    cmd = ["sed", "-i", expression, file_path]
    
    subprocess.run(cmd, check=True)
    print(f"Đã chạy xong sed thay thế  {old_escaped} thành {new_escaped} trên file: {file_path}")



def create_symlink(src: str, dst: str, overwrite: bool = True) -> None:
    """
    Tạo soft link (symbolic link) từ dst trỏ tới src.
    - src: Đường dẫn file hoặc thư mục gốc.
    - dst: Đường dẫn symlink cần tạo.
    - overwrite: Nếu True, tự động xóa symlink/file cũ nếu dst đã tồn tại.
    """
    import os
    # Chuyển src về đường dẫn tuyệt đối để tránh lỗi broken link khi chạy từ thư mục khác
    abs_src = os.path.abspath(src)
    
    if not os.path.exists(abs_src):
        raise FileNotFoundError(f"Đường dẫn gốc không tồn tại: {abs_src}")

    # Tạo sẵn thư mục cha của dst nếu chưa có
    parent_dir = os.path.dirname(os.path.abspath(dst))
    os.makedirs(parent_dir, exist_ok=True)

    # Xử lý nếu dst đã tồn tại
    if os.path.islink(dst) or os.path.isfile(dst):
        if overwrite:
            os.unlink(dst)
        else:
            raise FileExistsError(f"Đích đã tồn tại: {dst}")
    elif os.path.isdir(dst):
        raise IsADirectoryError(f"Đích đang là một thư mục thật (không tự xóa để đảm bảo an toàn): {dst}")

    os.symlink(abs_src, dst)
    print(f"Đã tạo symlink: {dst} -> {os.readlink(dst)}")



def create_folder(folder_path: str) -> None:
    """
    Tạo thư mục (bao gồm cả các thư mục cha trung gian nếu chưa tồn tại).
    Không báo lỗi nếu thư mục đã có sẵn.
    """
    from pathlib import Path
    path = Path(folder_path)
    path.mkdir(parents=True, exist_ok=True)
    print(f"Thư mục đã sẵn sàng: {path.resolve()}")

def export_all_package(default_path="/kaggle/working/all_packages"):
    """
    Xuất tất cả các package đã cài đặt trong môi trường hiện tại ra file requirements.txt.
    """
    run_command(f"mkdir -pv {default_path}/wheels")
    run_command(f"pip freeze > {default_path}/requirements.txt")
    print("Đã xuất tất cả package ra requirements.txt")
    run_command(f"pip download -r {default_path}/requirements.txt -d {default_path}/wheels")
    print("Đã tải tất cả package về thư mục wheels")

def restore_all_package(default_path="/kaggle/working/all_packages"):
    """
    Cài đặt tất cả các package từ file requirements.txt đã xuất trước đó.
    """
    run_command(f"pip install --no-index --find-links={default_path}/wheels -r {default_path}/requirements.txt")
    print("Đã cài đặt tất cả package từ requirements.txt")
    