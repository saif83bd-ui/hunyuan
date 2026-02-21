try:
    from hyvideo.inference import HunyuanVideoSampler
    print("✅ SUCCESS: HunyuanVideoSampler imported correctly!")
    
    # Test the from_pretrained gateway
    test_sampler = HunyuanVideoSampler.from_pretrained("./dummy_path")
    print("✅ SUCCESS: from_pretrained bridge is working!")
except Exception as e:
    print(f"❌ ERROR: {e}")