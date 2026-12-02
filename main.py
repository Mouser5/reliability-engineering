import argparse
from importlib import import_module

def main():
    parser = argparse.ArgumentParser(description='Расчёты надёжности, вариант 49')
    parser.add_argument('--task', type=int, choices=range(1, 8), help='Номер задания (по умолчанию все)')
    args = parser.parse_args()
    for task in [args.task] if args.task else range(1, 8):
        print(f'\nЗадание {task}')
        import_module(f'src.task_{task:02d}').run()
if __name__ == '__main__':
    main()
