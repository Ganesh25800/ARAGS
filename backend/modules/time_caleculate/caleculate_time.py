def calculate_total_time_taken(start: float, end: float) -> str:

    elapsed = end - start

    minutes, seconds = divmod(elapsed, 60)
    hours, minutes = divmod(minutes, 60)

    if hours > 0:
        return f"{int(hours)}h {int(minutes)}m {seconds:.2f}sec"

    elif minutes > 0:
        return f"{int(minutes)}m {seconds:.2f}sec"

    else:
        return f"{seconds:.2f}sec"