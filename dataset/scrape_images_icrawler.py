import json
import os
import shutil
from pathlib import Path

def scrape_images_with_icrawler(json_path, output_folder):
    """
    Scrape images using icrawler library (more reliable)
    """
    try:
        from icrawler.builtin import BingImageCrawler, GoogleImageCrawler
        crawler_available = True
    except ImportError:
        print("⚠️  icrawler not installed. Installing...")
        import subprocess
        subprocess.check_call(['pip', 'install', 'icrawler'])
        from icrawler.builtin import BingImageCrawler, GoogleImageCrawler
        crawler_available = True
    
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Load JSON data
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"📁 Output folder: {output_folder}")
    print(f"📊 Total items to process: {len(data)}")
    print("=" * 60)
    
    success_count = 0
    failed_count = 0
    
    for idx, item in enumerate(data):
        item_id = item['id']
        topik = item['topik']
        keyword = item.get('keyword', topik)
        
        # Create filename
        target_filename = f"{item_id}.jpg"
        target_path = os.path.join(output_folder, target_filename)
        
        # Skip if image already exists
        if os.path.exists(target_path):
            print(f"⏭️  [{idx+1}/{len(data)}] [{item_id}] Already exists, skipping...")
            success_count += 1
            continue
        
        print(f"🔍 [{idx+1}/{len(data)}] [{item_id}] Searching: {keyword}")
        
        # Create temporary folder for this download
        temp_folder = os.path.join(output_folder, f"temp_{item_id}")
        os.makedirs(temp_folder, exist_ok=True)
        
        try:
            # Use Bing Image Crawler (more reliable than Google)
            crawler = BingImageCrawler(
                storage={'root_dir': temp_folder},
                downloader_threads=1,
                log_level='ERROR'
            )
            
            # Download 1 image
            crawler.crawl(
                keyword=keyword,
                max_num=1,
                min_size=(200, 200)
            )
            
            # Find downloaded image
            downloaded_files = list(Path(temp_folder).glob('*'))
            
            if downloaded_files:
                # Move the first downloaded file to target location
                shutil.move(str(downloaded_files[0]), target_path)
                print(f"  ✓ Downloaded: {target_filename}")
                success_count += 1
            else:
                # Retry with topic
                print(f"  Retrying with topic: {topik}")
                crawler = BingImageCrawler(
                    storage={'root_dir': temp_folder},
                    downloader_threads=1,
                    log_level='ERROR'
                )
                crawler.crawl(
                    keyword=topik,
                    max_num=1,
                    min_size=(200, 200)
                )
                
                downloaded_files = list(Path(temp_folder).glob('*'))
                if downloaded_files:
                    shutil.move(str(downloaded_files[0]), target_path)
                    print(f"  ✓ Downloaded: {target_filename}")
                    success_count += 1
                else:
                    print(f"  ✗ Failed to download")
                    failed_count += 1
            
        except Exception as e:
            print(f"  ✗ Error: {e}")
            failed_count += 1
        
        finally:
            # Clean up temp folder
            if os.path.exists(temp_folder):
                shutil.rmtree(temp_folder, ignore_errors=True)
    
    print("=" * 60)
    print(f"✅ Successfully downloaded: {success_count}")
    print(f"❌ Failed: {failed_count}")
    print(f"📊 Total: {len(data)}")


if __name__ == "__main__":
    # Paths
    json_path = "blip2_dataset/image_collection_guide.json"
    output_folder = "blip2_dataset/images"
    
    print("🚀 Starting image scraping with icrawler...")
    print()
    
    scrape_images_with_icrawler(json_path, output_folder)
    
    print()
    print("🎉 Done!")
