"""MILC console companion. No password flags or environment variables."""
import argparse
import getpass
import sys
from pathlib import Path
import updates
from volumes import pp, full, restore, check


def prompt():
    check(sys.stdin is not None and sys.stdin.isatty(), '请在交互终端输入密钥')
    return getpass.getpass('PixPack 密钥（输入不显示） ')


def interactive():
    def ask(label):
        s = input(label+'  ').strip().strip('"')
        check(bool(s), '未输入路径')
        return s
    print('MILC  ·  PixPack')
    print('1 全量归档    2 还原分卷    3 创建增量    4 应用增量    5 深度全量试压')
    print('6 原文件转无加密 PNG    7 从无加密 PNG 还原文件    8 加密分卷转无加密 PNG')
    print('9 图集字节无损转无加密 PNG    10 从图集 PNG 还原')
    choice = ask('请选择 1 至 10')
    check(choice in {str(i) for i in range(1, 11)}, '选项无效')
    if choice in ('9', '10'):
        return ['image-pixels' if choice == '9' else 'restore-images',
                ask('图集目录' if choice == '9' else '图集 PNG 目录'), ask('新的输出目录')]
    if choice in ('6', '7', '8'):
        labels = {'6': '原文件或目录', '7': '无加密 PNG 目录', '8': '加密 PNG 目录或普通 .m22f'}
        if choice != '7':
            print('生成的 PNG 不加密，持有图片的人可提取所有文件。')
        args = ['restore-pixels' if choice == '7' else 'pixels', ask(labels[choice]), ask('新的输出目录')]
        if choice == '8':
            args.append('--from-encrypted')
        return args
    args = [['full'],['restore'],['delta'],['apply'],['full','--deep']][int(choice)-1]
    if choice in ('3','4'):
        args.append(ask('基础版 PNG 目录或普通全量包'))
    args.append(ask({'1':'原始 PNG 目录','2':'全量包','3':'新版 PNG 目录','4':'增量包','5':'原始 PNG 目录'}[choice]))
    args.append(ask('新的输出目录' if choice in ('2','4') else '新包路径（含文件名）'))
    if choice == '3':
        limit = input('补丁上限 MB（留空不限） ').strip()
        if limit:
            args.extend(['--max-mb',limit])
    return args


def main(args):
    ap = argparse.ArgumentParser(prog='milc-pixpack', description='MILC · PixPack 文件字节无损')
    commands = ap.add_subparsers(dest='op',required=True)
    for action,label in [('full','全量归档'),('restore','还原全量分卷'),('delta','创建加密增量包'),('apply','应用增量包')]:
        parser = commands.add_parser(action,help=label)
        if action in ('delta','apply'):
            parser.add_argument('base',type=Path,help='基础版 PNG 目录或普通 .m22f')
        parser.add_argument('input',type=Path)
        parser.add_argument('output',type=Path,help='全新输出路径')
        if action == 'delta':
            parser.add_argument('--max-mb',type=int,help='按十进制 MB 限制补丁大小')
        if action == 'full':
            parser.add_argument('--deep',action='store_true',help='本机解密试压并与普通全量比较')
    for name, label in [('pixels', '文件或目录转为无加密 RGB 分卷'), ('restore-pixels', '从无加密 PNG 还原文件')]:
        parser = commands.add_parser(name, help=label, description=label)
        parser.add_argument('input', type=Path)
        parser.add_argument('output', type=Path, help='新的输出目录')
        if name == 'pixels':
            parser.add_argument('--from-encrypted', action='store_true',
                                help='本机解密 PixPack 分卷目录或普通 .m22f，输出公开可读的 PNG')
            parser.add_argument('--compare-xz', action='store_true', help='额外试压整包 XZ，耗时较长')
            parser.add_argument('--workers', type=int, choices=range(1, 9), help='压缩线程上限')
            parser.add_argument('--legacy', action='store_true', help='使用基础编码路径，兼容旧解码器')
            parser.add_argument('--optimize-png', action='store_true', help='额外逐张试压 PNG 并保留更小版本')
    for name, label in [('image-pixels', '图集字节无损转无加密 PNG'), ('restore-images', '从图集 PNG 还原')]:
        parser = commands.add_parser(name, help=label, description=label)
        parser.add_argument('input', type=Path)
        parser.add_argument('output', type=Path)
        if name == 'image-pixels':
            parser.add_argument('--speed', choices=['balanced', 'high'], default='balanced')
            parser.add_argument('--threads', type=int, choices=range(1, 9), default=4)
    opt = ap.parse_args(args)
    a,b = opt.input,opt.output
    if opt.op in ('image-pixels', 'restore-images'):
        import image_pixels
        if opt.op == 'image-pixels':
            image_pixels.pack(a, b, opt.speed, opt.threads)
        else:
            image_pixels.restore(a, b)
    elif opt.op in ('pixels', 'restore-pixels'):
        import pixels
        if opt.op == 'pixels':
            if opt.from_encrypted:
                print('请确认输出位置可信，转换后图片不需要密钥即可还原。')
            pixels.pack(a, b, prompt() if opt.from_encrypted else None, opt.compare_xz,
                        opt.workers, opt.optimize_png, not opt.legacy)
        else:
            pixels.restore(a, b)
    elif opt.op == 'full':
        check(a.is_dir(),'全量输入须为分卷目录')
        if opt.deep:
            updates.deep(a,b,prompt())
        else:
            full(a,b)
    elif opt.op == 'restore':
        with a.open('rb') as f:
            encrypted = f.read(4) == pp.CRYPTO_MAGIC
        if encrypted:
            updates.unseal(a,b,prompt())
        else:
            restore(a,b)
    elif opt.op == 'delta':
        check(opt.max_mb is None or opt.max_mb > 0, '上限必须大于 0')
        updates.delta(opt.base,a,b,prompt(),None if opt.max_mb is None else opt.max_mb*1000000)
    else:
        updates.apply(opt.base,a,b,prompt())
    print('完成',b)


if __name__ == '__main__':
    menu = len(sys.argv)==1
    try:
        main(interactive() if menu else sys.argv[1:])
    except (Exception,KeyboardInterrupt) as exc:
        print('未完成',str(exc) or type(exc).__name__,file=sys.stderr)
        sys.exit(1)
    finally:
        if menu and sys.stdin and sys.stdin.isatty():
            try:
                input('按回车退出')
            except (EOFError,KeyboardInterrupt):
                pass
