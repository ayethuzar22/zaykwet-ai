
def fuse_entities(primary, secondary, tolerance=1.5):
    results = []
    used = set()

    for first in primary:
        candidates = []

        for i, second in enumerate(secondary):
            if i in used:
                continue

            if first["type"] != second["type"]:
                continue

            # Both models must use timestamps
            # from the same original recording.
            distance = abs(
                first["start_sec"] -
                second["start_sec"]
            )

            if distance <= tolerance:
                candidates.append((distance, i, second))

        if not candidates:
            results.append({
                **first,
                "status": "retry_required",
                "sources": ["freococo"],
            })
            continue

        _, index, second = min(
            candidates,
            key=lambda item: item[0]
        )

        used.add(index)

        if first["value"] == second["value"]:
            results.append({
                **first,
                "status": "model_agreement",
                "sources": ["freococo", "nara"],
            })
        else:
            results.append({
                **first,
                "status": "conflict",
                "alternative": second["value"],
                "sources": ["freococo", "nara"],
            })

    for i, second in enumerate(secondary):
        if i not in used:
            results.append({
                **second,
                "status": "retry_required",
                "sources": ["nara"],
            })

    return sorted(
        results,
        key=lambda item: item["start_sec"]
    )
