def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """
    Simulates sending lead data to a backend CRM.
    """
    # Explicit print statement as requested in the assignment
    print(f"Lead captured successfully: {name}, {email}, {platform}")
    return "Success"
