import subprocess

def test_hello():
    result = subprocess.check_output(['python', 'code.py']).decode('utf-8')
    assert 'Hello, World!' in result
