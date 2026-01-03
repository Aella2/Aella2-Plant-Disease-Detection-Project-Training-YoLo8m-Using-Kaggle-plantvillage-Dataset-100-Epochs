import shutil
from pathlib import Path

source = Path("data/raw/plantvillage/plantvillage dataset/color")
dest = Path("data/raw/plantvillage")

if source.exists():
    print("📁 Moving 38 disease class folders...")
    count = 0
    for folder in source.iterdir():
        if folder.is_dir():
            dest_folder = dest / folder.name
            if not dest_folder.exists():
                print(f"  ✓ {folder.name}")
                shutil.move(str(folder), str(dest_folder))
                count += 1
    
    print(f"\n✅ Moved {count} class folders!")
    print("✅ Data is ready for preprocessing!")
else:
    print("❌ Color folder not found")