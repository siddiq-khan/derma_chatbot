function sendMessage() {
  let msg = document.getElementById("userMsg").value;
  if (msg.trim() === "") return;

  let chatBox = document.getElementById("chatBox");

  chatBox.innerHTML += `<div class="user">${msg}</div>`;
  document.getElementById("userMsg").value = "";

  fetch("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message: msg })
  })
  .then(response => response.json())
  .then(data => {
    // ✅ Show bot reply
    chatBox.innerHTML += `<div class="bot">${data.reply}</div>`;
    chatBox.scrollTop = chatBox.scrollHeight;

    // ✅ Handle location request
    if (data.action === "request_location") {
      requestUserLocation();
    }
  });
}

// ---------------- IMAGE PREVIEW ----------------
function previewImage(event) {
  const img = document.getElementById("preview");
  img.src = URL.createObjectURL(event.target.files[0]);
  img.style.display = "block";
}

// ---------------- LOCATION ----------------
function requestUserLocation() {
  if (!navigator.geolocation) {
    alert("Geolocation not supported");
    return;
  }

  navigator.geolocation.getCurrentPosition(
    (position) => {
      sendLocationToServer(
        position.coords.latitude,
        position.coords.longitude
      );
    },
    () => {
      alert("Location permission denied");
    }
  );
}

function sendLocationToServer(lat, lng) {
  fetch("/get_location", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      lat: lat,
      lng: lng
    })
  })
  .then(res => res.json())
  .then(data => showDoctors(data));
}

// ---------------- SHOW DOCTORS ----------------
function showDoctors(doctors) {
  let chatBox = document.getElementById("chatBox"); // ✅ consistent ID

  doctors.forEach(doc => {
    let msg = `
      <div class="bot">
        🏥 <b>${doc.name}</b><br>
        ⭐ Rating: ${doc.rating}<br>
        <a href="${doc.map_link}" target="_blank">Open in Maps</a>
      </div>
    `;
    chatBox.innerHTML += msg;
  });

  chatBox.scrollTop = chatBox.scrollHeight;
}
