import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import os from "os";


function getLocalIp(): string {
  const interfaces = os.networkInterfaces();

  const candidates: {
    name: string;
    ip: string;
  }[] = [];

  for (const [name, addresses] of Object.entries(interfaces)) {
    if (!addresses) continue;

    for (const address of addresses) {
      if (
        address.family === "IPv4" &&
        !address.internal &&
        !address.address.startsWith("127.") &&
        !address.address.startsWith("169.254.")
      ) {
        candidates.push({
          name: name.toLowerCase(),
          ip: address.address,
        });
      }
    }
  }

  const preferredNames = [
    "wi-fi",
    "wifi",
    "ethernet",
    "wlan",
    "eth",
  ];

  for (const preferred of preferredNames) {
    const match = candidates.find(
      ({ name }) =>
        name.includes(preferred) &&
        !name.includes("wsl") &&
        !name.includes("veth") &&
        !name.includes("virtualbox") &&
        !name.includes("vmware")
    );

    if (match) {
      return match.ip;
    }
  }

  const physical = candidates.find(
    ({ name, ip }) =>
      !name.includes("wsl") &&
      !name.includes("veth") &&
      !name.includes("virtualbox") &&
      !name.includes("vmware") &&
      !ip.startsWith("192.168.56.")
  );

  return physical?.ip ?? candidates[0]?.ip ?? "127.0.0.1";
}


const detectedIp = getLocalIp();

console.log(
  `[CebaData] IP LAN detectada: ${detectedIp}`
);


export default defineConfig({
  plugins: [react()],

  define: {
    "import.meta.env.VITE_DETECTED_IP":
      JSON.stringify(detectedIp),
  },

  server: {
    host: "0.0.0.0",
    port: 5173,
  },

  preview: {
    host: "0.0.0.0",
    port: 4173,
  },
});
