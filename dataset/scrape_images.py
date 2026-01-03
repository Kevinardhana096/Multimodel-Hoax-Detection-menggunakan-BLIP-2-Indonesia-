import json
import os
import requests
from urllib.parse import quote
import time
from pathlib import Path

def download_image_from_bing(query, save_path, timeout=10):
    """
    Download image from Bing Image Search
    """
    try:
        # Bing Image Search URL
        search_url = f"https://www.bing.com/images/search?q={quote(query)}&FORM=HDRSC2"
        
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        
        # Get search results page
        response = requests.get(search_url, headers=headers, timeout=timeout)
        response.raise_for_status()
        
        # Simple parsing to find image URLs (looking for murl pattern)
        import re
        pattern = r'"murl":"([^"]+)"'
        matches = re.findall(pattern, response.text)
        
        if not matches:
            print(f"  ⚠️  No images found for: {query}")
            return False
        
        # Try to download the first few images until one succeeds
        for i, img_url in enumerate(matches[:5]):  # Try first 5 images
            try:
                img_response = requests.get(img_url, headers=headers, timeout=timeout)
                img_response.raise_for_status()
                
                # Save image
                with open(save_path, 'wb') as f:
                    f.write(img_response.content)
                
                print(f"  ✓ Downloaded: {save_path}")
                return True
                
            except Exception as e:
                if i < 4:  # If not the last attempt
                    continue
                else:
                    print(f"  ✗ Failed to download image: {e}")
                    return False
        
        return False
        
    except Exception as e:
        print(f"  ✗ Error searching for '{query}': {e}")
        return False


def scrape_images_from_guide(json_path, output_folder):
    """
    Scrape images based on the image collection guide JSON
    """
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
    
    for item in data:
        item_id = item['id']
        topik = item['topik']
        keyword = item.get('keyword', topik)
        
        # Create filename
        filename = f"{item_id}.jpg"
        save_path = os.path.join(output_folder, filename)
        
        # Skip if image already exists
        if os.path.exists(save_path):
            print(f"⏭️  [{item_id}] Already exists, skipping...")
            success_count += 1
            continue
        
        print(f"🔍 [{item_id}] Searching: {keyword}")
        
        # Try to download image
        if download_image_from_bing(keyword, save_path):
            success_count += 1
        else:
            # Try with topic if keyword fails
            print(f"  Retrying with topic: {topik}")
            if download_image_from_bing(topik, save_path):
                success_count += 1
            else:
                failed_count += 1
        
        # Rate limiting - be respectful to the server
        time.sleep(2)
    
    print("=" * 60)
    print(f"✅ Successfully downloaded: {success_count}")
    print(f"❌ Failed: {failed_count}")
    print(f"📊 Total: {len(data)}")


if __name__ == "__main__":
    # Paths
    json_path = "blip2_dataset/image_collection_guide.json"
    output_folder = "blip2_dataset/images"
    
    print("🚀 Starting image scraping...")
    print()
    
    scrape_images_from_guide(json_path, output_folder)
    
    print()
    print("🎉 Done!")
