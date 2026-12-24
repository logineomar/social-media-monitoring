"""Short names for Mariam's (MT) topics, written from her keywords."""
TOPICS = {0: "Airline in general", 1: "App is easy to use", 2: "App in general", 3: "Love / beautiful", 4: "App login and crashes",
          5: "Man City sponsorship", 6: "Emotional reactions", 7: "Religious phrases", 8: "Enjoyed the video", 9: "Premium economy",
          10: "Flights and cancellations", 11: "Food", 12: "Seats", 13: "Customer service", 14: "Business class", 15: "Video reviewers",
          16: "Alcohol", 17: "AI and logo", 18: "Headphones", 19: "Bad experience", 20: "Family", 21: "Music", 22: "Christmas",
          23: "Racing and champions", 24: "Dates and age", 25: "Virtual windows", 26: "Check-in", 27: "Loyalty and partners",
          28: "Currency", 29: "UK chat"}

# Left out of the complaints view because they are not about the airline.
MT_LEFT_OUT = {5, 17, 20, 21, 22, 25, 29}      # Mariam's own list: single-video and junk topics (MT report, section "Topics left out")
MI_LEFT_OUT = {6, 7, 8, 15, 24}                # reactions, religious phrases, praise of the video, reviewers, dates (to confirm with MT)
NOT_AIRLINE = MT_LEFT_OUT | MI_LEFT_OUT
LAST_TOPIC_DAY = "2026-12-13"                  # her topics use the 13 December data
