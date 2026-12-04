set -e
mkdir -p /root/oldphoto/{raw,work,out,repo,weights,logs,draft}
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-pip python3-venv unzip bzip2 build-essential cmake pkg-config libgl1 libglib2.0-0 git
python3 -m venv /root/oldphoto/venv
/root/oldphoto/venv/bin/pip install -q --upgrade pip setuptools wheel
/root/oldphoto/venv/bin/python -V
echo "BASE_DONE"
